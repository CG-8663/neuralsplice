import NeuralSplice.Specs.XkvWire

namespace NeuralSplice.XkvWire

theorem header_check_sound {cap expectedSeq : Nat} {h : RawHeader} {ft : FType}
    (ok : checkHeader cap expectedSeq h = .ok ft) :
    h.magic = magicBytes ∧
    FType.ofUInt8 h.ftype = some ft ∧
    h.flags = 0 ∧
    h.reserved = 0 ∧
    h.seq.toNat = expectedSeq ∧
    h.payloadLen.toNat ≤ cap ∧
    (ft = .chunk → h.payloadLen.toNat ≥ chunkHeadSize) ∧
    (ft = .state → h.payloadLen.toNat ≥ stateHeadSize) ∧
    (ft = .endFrame → h.payloadLen.toNat = 0) := by
  unfold checkHeader at ok
  split at ok
  · cases ok
  · rename_i hmagic
    split at ok
    · cases ok
    · rename_i ft' hft
      dsimp only at ok
      split at ok
      · cases ok
      · rename_i hcond
        injection ok with hfeq
        subst hfeq
        have hm : h.magic = magicBytes := by
          simpa [bne_iff_ne] using hmagic
        simp only [Bool.or_eq_true, Bool.and_eq_true, bne_iff_ne, beq_iff_eq,
          decide_eq_true_eq, not_or, not_and] at hcond
        rcases hcond with ⟨⟨⟨⟨⟨hfl, hres⟩, hseq⟩, hcap⟩, hshort⟩, hend⟩
        refine ⟨hm, hft, Decidable.of_not_not hfl, Decidable.of_not_not hres,
          Decidable.of_not_not hseq, by omega, ?_, ?_, ?_⟩
        · intro hc
          have := hshort.1 hc
          omega
        · intro hs
          have := hshort.2 hs
          omega
        · intro he
          exact Decidable.of_not_not (hend he)

end NeuralSplice.XkvWire
