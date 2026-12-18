import NeuralSplice.Specs.Chunks

namespace NeuralSplice.Chunks

-- A gap and overlap can cancel in the byte count; neither passes tiling.
example : tiles 6 2 [(2,2), (3,2)] = false := by decide
example : tiles 6 2 [(2,3), (5,1)] = true := by decide

end NeuralSplice.Chunks
