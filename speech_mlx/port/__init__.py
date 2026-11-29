"""Tools for porting a PyTorch model to MLX and proving the port matches, from the method used for every model in
speech_mlx (docs/PORTING.md).

  weights   PyTorch tensors -> MLX layout (convolutions channels-last, weight norm folded, batch norm), and
            load_torch_weights(): copy a PyTorch module's weights into an MLX module you wrote with the same names
  auto      convert(): an MLX module mirroring a PyTorch module built from standard layers (Linear, Conv, norms,
            activations, Embedding, Sequential, ...); register() a converter for your own layer types
  parity    compare() two outputs, layerwise() to find the first layer where MLX and PyTorch part ways,
            devices() to find where PyTorch on the CPU and on the Apple GPU part ways, no_torch() to prove a
            process runs without PyTorch
  ../store  save()/load() any tree of MLX arrays and speech_mlx objects without the code that built it

PyTorch is needed only while converting and checking; import these modules where PyTorch is installed.
"""
