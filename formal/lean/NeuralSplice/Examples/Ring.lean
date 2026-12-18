import NeuralSplice.Specs.Ring

namespace NeuralSplice.Ring

example : (commit (submit [7,1,2,3] [4,5,6,7,8,9,10,11]) 2 false).map logical = some [7,1,2,3,4,5,6,7,8,9] := by decide
example : (commit (submit [7,1,2,3] [4]) 0 false).map logical = some [7,1,2,3,4] := by decide
example : (commit (submit [7] [1,2,3,4]) (3-1) false).map logical = some [7,1,2] := by decide
example : (commit (submit [7] [1,2,3,4,5,6,7,8,9]) 1 false).map logical = none := by decide
example : (commit (submit [7] [1,2,3,4,5,6,7,8]) 7 false).map logical = some [7,1] := by decide
example : (commit (submit [7] [1,2,3,4,5,6,7,8]) 8 false).map logical = none := by decide
example : (commit (submit [7,1,2,3,4] [5]) 1 false).map logical = none := by decide
example : ((commit (submit [7] [1,2,3,4]) (4-1-0) true).map logical).map
    (fun kept => kept ++ [1]) ≠ some [7,1] := by decide

end NeuralSplice.Ring
