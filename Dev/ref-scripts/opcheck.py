import onnx, sys, collections
m = onnx.load(sys.argv[1])
g = m.graph
print("opset", [ (o.domain,o.version) for o in m.opset_import])
print("inputs", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in g.input])
print("outputs", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in g.output])
c = collections.Counter(n.op_type for n in g.node)
print(len(g.node), "nodes"); print(c)
attrs = collections.defaultdict(set)
for n in g.node:
    for a in n.attribute:
        attrs[n.op_type].add(a.name)
print(dict(attrs))
print("initializers", len(g.initializer), set(onnx.TensorProto.DataType.Name(t.data_type) for t in g.initializer))
