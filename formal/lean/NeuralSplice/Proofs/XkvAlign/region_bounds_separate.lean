import NeuralSplice.Specs.XkvAlign

namespace NeuralSplice.XkvAlign

theorem region_bounds_separate
    (fileSize maxSlots regionSize dirOffset dataOffset dataCap page cacheLine slotBytes dirMin : Nat)
    (h : regionBoundsOk fileSize maxSlots regionSize dirOffset dataOffset dataCap
      page cacheLine slotBytes dirMin) :
    dirOffset + maxSlots * slotBytes ≤ dataOffset ∧
      dataOffset + dataCap = regionSize ∧
      dataOffset ≤ fileSize := by
  unfold regionBoundsOk at h
  omega

end NeuralSplice.XkvAlign
