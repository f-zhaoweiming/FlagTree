"""Graph and numerical contracts of FP32 pool and standardized-score regions."""
import os
import unittest
from unittest.mock import patch

import torch
from torch import fx, nn
import torch.nn.functional as F

from triton.experimental.graph_fusion import _scoring_templates as scoring
from triton.experimental.graph_fusion import _template_local_fusion as local


class Pool(nn.Module):
    def __init__(self, *, expanded=False, side=False, p=2):
        super().__init__()
        self.expanded, self.side, self.p = expanded, side, p

    def forward(self, x, mask):
        w = mask.unsqueeze(-1)
        if self.expanded:
            w = w.expand_as(x)
        w = w.to(torch.float32)
        product = x * w
        numerator = product.sum(1)
        count = w.sum(1)
        mean = numerator / torch.clamp(count, min=1e-9)
        if self.expanded:
            mean = torch.cat([mean], dim=-1)
        v = F.normalize(mean, p=self.p, dim=1, eps=1e-12)
        return (v, product, count) if self.side else v


class Traditional(nn.Module):
    def forward(self, x, mean, scale, weight, bias):
        standardized = (x - mean) * scale
        scores = torch.sigmoid(F.linear(standardized, weight, bias))
        return scores, scores >= 0.5


class Recommend(nn.Module):
    def forward(self, ids, table, dense, bias):
        crossed = F.embedding(ids, table) * dense.unsqueeze(1)
        return crossed, torch.sigmoid(crossed.sum((-1, -2)) + bias)


def ml_fixture(k):
    rng = torch.Generator().manual_seed(20261127)
    mean = torch.randn(k, generator=rng) / 8
    scale = torch.rand(k, generator=rng) + .5
    w = torch.randn(8, k, generator=rng) / 8
    b = torch.randn(8, generator=rng) / 8
    # Exactly representable zero logit plus rows on each side of the threshold.
    b[0] = 0
    x = torch.randn(34, k, generator=rng)
    x[:3] = torch.stack((mean, mean + w[0], mean - w[0]))
    return x, mean, scale, w, b


def ml_reference(x, mean, scale, w, b):
    standardized = (x - mean) * scale
    logits = torch.stack([(standardized * row).sum(1) + offset for row, offset in zip(w, b)], dim=1)
    prob = 1 / (1 + torch.exp(-logits))
    return prob, prob.ge(.5)


def sigmoid_edge_fixture():
    # One live coefficient makes the intended logit exact, independent of sum order.
    # Fill all eight columns to replay new values on the standard compiled shape.
    x = torch.zeros(34, 64)
    x[:, 0] = torch.tensor([*(i * 2.0**-26 for i in range(-17, 5)),
                            -87., -80., -40., -21., -17., -12., -2., 2., 12., 17., 40., 80.])
    weights = torch.zeros(8, 64)
    weights[:, 0] = 1.
    return x, torch.zeros(64), torch.ones(64), weights, torch.zeros(8)


class ScoringTests(unittest.TestCase):
    def test_mma_region_preserves_live_probability_and_label_order(self):
        def swapped(x, mean, scale, weight, bias):
            p = torch.sigmoid(F.linear((x - mean) * scale, weight, bias))
            return p >= 0.5, p

        args = ml_fixture(64)
        for model in (Traditional(), swapped):
            gm = fx.symbolic_trace(model)
            audit = {}
            fused = local.partition_regions(gm, (scoring.LABELS,), lambda module, row: module, audit)
            region, = audit['regions']
            self.assertEqual(sorted(region['result_order']), [0, 1])
            torch.testing.assert_close(fused(*args), model(*args))

        def other_threshold(x, mean, scale, weight, bias):
            p = torch.sigmoid(F.linear((x - mean) * scale, weight, bias))
            return p, p >= 0.25

        def strict(x, mean, scale, weight, bias):
            p = torch.sigmoid(F.linear((x - mean) * scale, weight, bias))
            return p, p > 0.5

        for fn in (other_threshold, strict):
            self.assertFalse(local.discover_regions(fx.symbolic_trace(fn), (scoring.LABELS,))[0])

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'Triton CPU interpreter')
    def test_mma_probability_and_labels_share_rounded_probability(self):
        from triton.experimental.graph_fusion._p800_scoring_kernels import standardized_mma_probability_labels
        for host in (ml_fixture(256), sigmoid_edge_fixture()):
            x, mean, scale, w, b = host
            width = x.shape[1]
            prob = torch.empty(34, 8)
            labels = torch.empty_like(prob, dtype=torch.uint8)
            standardized_mma_probability_labels[(3,)](*host, prob, labels, 34, width, 8, width, 16)
            ref, _ = ml_reference(*host)
            torch.testing.assert_close(prob, ref, atol=3e-7, rtol=2e-6)
            self.assertTrue(torch.equal(labels, prob >= 0.5))
            self.assertTrue(labels.any() and (~labels).any())

    @unittest.skipUnless(torch.cuda.is_available(), 'P800 device required')
    def test_p800_mma_keeps_each_rows_reciprocal(self):
        from triton.experimental.graph_fusion._p800_inductor_gelu import _on_p800
        from triton.experimental.graph_fusion._p800_scoring_kernels import standardized_mma_probability_labels
        if not _on_p800(torch.device('cuda', torch.cuda.current_device())):
            self.skipTest('KL3 SDNN regression')
        for width in (64, 256):
            host = ml_fixture(width)
            device_inputs = tuple(value.cuda() for value in host)
            probability = torch.empty((34, 8), device=device_inputs[0].device)
            label_bytes = torch.empty_like(probability, dtype=torch.uint8)
            standardized_mma_probability_labels[(3,)](
                *device_inputs, probability, label_bytes, 34, width, 8, width, 16,
                resource_kind='sdnn', enable_fp_fusion=False, num_warps=4, num_stages=1)
            actual, labels = probability.cpu(), label_bytes.cpu().view(torch.bool)
            expected, expected_labels = ml_reference(*host)
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=3e-7)
            self.assertTrue(torch.equal(labels, expected_labels))
            self.assertTrue(torch.equal(labels, actual >= 0.5))

    def test_sdnn_rows_are_an_independent_standardized_score_candidate(self):
        candidates = local._template_schedules(('standardized_linear_sigmoid',), (512,))
        self.assertEqual(candidates, [('rows', None, {}), ('sdnn_rows', None, {'scoring_resource': 'sdnn'})])
        self.assertEqual(local._template_schedules(('masked_pool_l2',), (512,)), [('rows', None, {})])
        both = ('masked_pool_l2', 'standardized_linear_sigmoid')
        self.assertEqual(local._template_schedules(both, (512,)), [('rows', None, {})])

    def test_optional_sdnn_lowering_failure_keeps_cluster(self):
        model = Traditional().eval()
        inputs = [(ml_fixture(64), {})]
        record = {}
        def refuse_sdnn(pipeline, examples):
            if pipeline.row_options.get('scoring_resource') == 'sdnn':
                raise RuntimeError('PassManager::run failed: layout mismatch')
        with torch.no_grad(), patch.object(local, '_p800_model', return_value=True), \
                patch.object(local._Pipeline, 'prepare_examples', refuse_sdnn):
            routes = local.template_local_candidate_routes(model, prepare=lambda *args: (args, {}),
                                                          validation_inputs=inputs, record=record)
        name = 'local_templates_standardized_linear_sigmoid_'
        self.assertIn(name + 'rows', routes)
        self.assertNotIn(name + 'sdnn_rows', routes)
        rejected = [r for r in record['rejected_implementations'] if r['name'] == name + 'sdnn_rows']
        self.assertEqual(len(rejected), 1)
        self.assertIn('layout mismatch', rejected[0]['reason'])

    def test_pool_partitions_complete_region_and_retains_extra_outputs(self):
        for expanded in (False, True):
            for side in (False, True):
                model = Pool(expanded=expanded, side=side)
                audit = {}
                gm = local.partition_regions(fx.symbolic_trace(model), ('masked_pool_l2',), lambda gm, row: gm, audit)
                row, = audit['regions']
                self.assertEqual(row['single_result'], not side)
                self.assertEqual(len(row['outputs']), 3 if side else 1)
                for batch in (3, 2):
                    x = torch.randn(batch, 17, 32)
                    mask = torch.rand(batch, 17) > .4
                    mask[-1].zero_()
                    actual = gm(x, mask)
                    if side:
                        actual, masked, count = actual
                        torch.testing.assert_close(masked, torch.where(mask.unsqueeze(-1), x, 0.))
                        counts = mask.sum(1, keepdim=True).float()
                        torch.testing.assert_close(count, counts.expand_as(count) if expanded else counts)
                    for value, seq, valid in zip(actual, x, mask):
                        mean = seq[valid].mean(0) if valid.any() else torch.zeros_like(value)
                        torch.testing.assert_close(value, mean / max(mean.norm().item(), 1e-12))

    def test_other_norms_and_different_count_sources_remain_unmatched(self):
        def distinct(x, m, other):
            w = m.unsqueeze(-1).to(torch.float32)
            mean = (x * w).sum(1) / other.sum(1).clamp_min(1)
            return F.normalize(mean, dim=1)
        for fn in (Pool(p=1), distinct):
            self.assertFalse(local.discover_regions(fx.symbolic_trace(fn), ('masked_pool_l2',))[0])

    def test_scoring_shape_precision_and_threshold_boundaries(self):
        gm = fx.symbolic_trace(Traditional())
        match, = local.discover_regions(gm)[0]
        self.assertEqual(match[0].template_id, 'standardized_linear_sigmoid')
        for width in (64, 256, 257):
            args = ml_fixture(width)
            self.assertEqual(scoring.eligible(match[1].kind, args), width <= 256)
            scores, labels = ml_reference(*args)
            self.assertEqual(labels[:3, 0].tolist(), [True, True, False])
            self.assertEqual(scores[0, 0].item(), .5)
            torch.testing.assert_close(gm(*args), (scores, labels))
        self.assertFalse(scoring.eligible(match[1].kind, tuple(t.half() for t in args)))

    def test_pool_only_accepts_same_batch_and_token_axes(self):
        for h, t, accepted in ((32, 17, True), (384, 17, True), (384, 65, False)):
            x = torch.empty(2, t, h)
            self.assertEqual(scoring.eligible('masked_pool_l2', (x, torch.ones(2, t, dtype=torch.bool))), accepted)
            self.assertFalse(scoring.eligible('masked_pool_l2', (x, torch.ones(t, 2))))

    def test_untouched_operators_between_matched_nodes_keep_order(self):
        def mutated(x, m, scale, w, b):
            centered = x - m
            x.add_(1)
            return torch.sigmoid(F.linear(centered * scale, w, b))
        selected, rejected = local.discover_regions(fx.symbolic_trace(mutated))
        self.assertEqual(selected, [])
        self.assertEqual(rejected[0]['reason'], 'intervening_computation_or_side_effect')

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'Triton CPU interpreter')
    def test_actual_row_programs_against_cpu_references(self):
        import triton
        from triton.experimental.graph_fusion._p800_scoring_kernels import masked_pool_l2, standardized_linear_sigmoid

        rng = torch.Generator().manual_seed(23)
        for tokens, hidden in ((17, 32), (17, 384), (64, 512), (13, 31), (1, 1)):
            mask = torch.randint(2, (3, tokens), generator=rng)
            mask[-1].zero_()
            x = torch.randn(3, tokens, hidden, generator=rng)
            result = torch.empty(3, hidden)
            masked_pool_l2[(3,)](x, mask, result, tokens, hidden, triton.next_power_of_2(hidden), 1e-9, 1e-12)
            torch.testing.assert_close(result, Pool()(x, mask), atol=3e-4, rtol=3e-4)
        for width, classes in ((1, 1), (64, 8), (155, 7), (256, 32)):
            x, mean, scale, _, _ = ml_fixture(width)
            w = torch.randn(classes, width, generator=rng)
            b = torch.randn(classes, generator=rng)
            b[0] = 0
            result = torch.empty(len(x), classes)
            standardized_linear_sigmoid[(len(x),)](x, mean, scale, w, b, result, width, classes,
                                                   triton.next_power_of_2(width), triton.next_power_of_2(classes))
            probs, labels = ml_reference(x, mean, scale, w, b)
            torch.testing.assert_close(result, probs, atol=3e-4, rtol=3e-4)
            torch.testing.assert_close(result >= .5, labels)
        args = sigmoid_edge_fixture()
        # Adjacent FP32 operands on either edge of the KL3 native sigmoid tie.
        endpoints = torch.tensor([-1271827944,-1271827945,870174365,870174366],dtype=torch.int32).view(torch.float32)
        for logits in (args[0][:, 0].clone(), endpoints.repeat(9)[:34]):
            args[0][:, 0] = logits
            probabilities, labels = ml_reference(*args)
            result = torch.empty_like(probabilities)
            standardized_linear_sigmoid[(34,)](*args, result, 64, 8, 64, 8, SDNN=True)
            torch.testing.assert_close(result, probabilities, rtol=2e-6, atol=0.)
            if torch.equal(logits[:4], endpoints):
                native = torch.tensor([0.4999999403953552,.5,.5,.5000000596046448])
                torch.testing.assert_close(result[:,0], native.repeat(9)[:34], atol=0., rtol=0.)
            else:
                self.assertTrue(torch.equal(result >= .5, labels))
