# Runs an MDX-Net ONNX model in onnxruntime on a small (1,4,F,32) input; writes input/output float32.
import onnx, onnxruntime as ort, numpy as np, sys
src, out = sys.argv[1], sys.argv[2]
m = onnx.load(src)
d = m.graph.input[0].type.tensor_type.shape.dim
d[0].dim_value = 1; d[3].dim_value = 32
o = m.graph.output[0].type.tensor_type.shape.dim
o[0].dim_value = 1; o[3].dim_value = 32
F = d[2].dim_value
s = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
rng = np.random.default_rng(1)
x = (rng.standard_normal((1,4,F,32)) * 3).astype(np.float32)
y = s.run(None, {m.graph.input[0].name: x})[0]
x.tofile(out + '.in'); y.astype(np.float32).tofile(out + '.out')
print(F, y.shape, float(np.abs(y).mean()))
