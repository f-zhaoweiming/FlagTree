d=/tmp/cam-interface.f61RD7xm
bash "$d/enter" 1 -c 'import ctypes,struct,socket,math;print(ctypes.CDLL("libcnrt.so"));print(ctypes.CDLL("libcnnl.so"))'
