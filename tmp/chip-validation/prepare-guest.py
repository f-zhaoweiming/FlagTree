from pathlib import Path
import subprocess,os,shutil,hashlib
base=Path('tmp/chip-vpn-vm').resolve()
os.umask(0o077)
env=dict(os.environ,LD_LIBRARY_PATH=str(base/'runtime/usr/lib/x86_64-linux-gnu')+':'+str(base/'runtime/usr/lib'))
qbin=base/'runtime/usr/bin'
for name in ['guest-admin','guest-host']:
 key=base/name
 if not key.exists():subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',key],check=True)
seed=base/'seed';seed.mkdir(exist_ok=True)
conf="""#cloud-config
hostname: cam-vpn
manage_etc_hosts: true
ssh_pwauth: false
disable_root: true
users:
  - name: vpnlab
    gecos: VPN lab
    groups: [adm, sudo, audio, video, plugdev]
    shell: /bin/bash
    lock_passwd: true
    sudo: ["ALL=(ALL) NOPASSWD:ALL"]
    ssh_authorized_keys:
      - PUBKEY
ssh_keys:
  ed25519_private: |
PRIVKEY
  ed25519_public: HOSTKEY
apt:
  preserve_sources_list: false
  primary:
    - arches: [default]
      uri: https://mirrors.tuna.tsinghua.edu.cn/ubuntu
  security:
    - arches: [default]
      uri: https://mirrors.tuna.tsinghua.edu.cn/ubuntu
write_files:
  - path: /etc/apt/apt.conf.d/80lab-net
    content: |
      Acquire::ForceIPv4 "true";
      Acquire::Retries "2";
  - path: /etc/lightdm/lightdm.conf.d/80-vpn-session.conf
    content: |
      [Seat:*]
      autologin-user=vpnlab
      autologin-user-timeout=0
      user-session=openbox
      autologin-session=openbox
runcmd:
  - [bash, -c, "mkdir -p /mnt/vpntools && mount -o ro LABEL=VPNTOOLS /mnt/vpntools"]
  - [bash, -c, "set -e; export DEBIAN_FRONTEND=noninteractive; apt-get update && apt-get install -y --no-install-recommends xserver-xorg-core xserver-xorg-video-all xserver-xorg-input-all lightdm lightdm-gtk-greeter openbox xterm dbus-x11 fonts-noto-cjk fonts-dejavu-core iptables iproute2 ca-certificates x11-xserver-utils libnss3 libatk-bridge2.0-0 libgbm1 libasound2 libxss1 libgtk-3-0 libnotify4 libxtst6 libsecret-1-0 libappindicator3-1 /mnt/vpntools/atrust.deb && systemctl enable --now lightdm && touch /var/lib/cloud/vpn-desktop-ready"]
"""
def pub(n):return (base/(n+'.pub')).read_text().strip()
conf=conf.replace('PUBKEY',pub('guest-admin')).replace('HOSTKEY',pub('guest-host')).replace('PRIVKEY','\n'.join('    '+l for l in (base/'guest-host').read_text().splitlines()))
(seed/'user-data').write_text(conf);(seed/'meta-data').write_text('instance-id: cam-vpn-01\nlocal-hostname: cam-vpn\n')
known=base/'guest_known_hosts';known.write_text('[127.0.0.1]:22491 '+' '.join(pub('guest-host').split()[:2])+'\n')
def run(args):subprocess.run(args,env=env,check=True,stdout=subprocess.DEVNULL)
run([qbin/'genisoimage','-quiet','-output',base/'seed.iso','-volid','cidata','-joliet','-rock',seed/'user-data',seed/'meta-data'])
run([qbin/'genisoimage','-quiet','-output',base/'tools.iso','-volid','VPNTOOLS','-graft-points','-joliet','-rock','atrust.deb='+str(base/'aTrust-ubuntu.deb')])
disk=base/'vpn-lab.qcow2'
if not disk.exists():run([qbin/'qemu-img','create','-f','qcow2','-F','qcow2','-b',base/'images/jammy-server-cloudimg-amd64.img',disk,'18G'])
rom=base/'firmware';rom.mkdir(exist_ok=True)
for sub in ('seabios','qemu'):
 for p in (base/'runtime/usr/share'/sub).glob('*'):
  if p.is_file() and not (rom/p.name).exists():(rom/p.name).symlink_to(p)
print('独立虚拟磁盘、NAT 启动介质与本机回环 SSH 身份已就绪')
