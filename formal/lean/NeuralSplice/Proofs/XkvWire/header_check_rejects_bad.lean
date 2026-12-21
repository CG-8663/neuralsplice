import NeuralSplice.Specs.XkvWire
import NeuralSplice.Proofs.XkvWire.header_check_sound

namespace NeuralSplice.XkvWire

theorem header_check_rejects_bad (cap expectedSeq : Nat) (h : RawHeader)
    (bad : h.magic ≠ magicBytes ∨ FType.ofUInt8 h.ftype = none ∨ h.flags ≠ 0 ∨
           h.reserved ≠ 0 ∨ h.seq.toNat ≠ expectedSeq ∨ h.payloadLen.toNat > cap ∨
           (FType.ofUInt8 h.ftype = some .chunk ∧ h.payloadLen.toNat < chunkHeadSize) ∨
           (FType.ofUInt8 h.ftype = some .state ∧ h.payloadLen.toNat < stateHeadSize) ∨
           (FType.ofUInt8 h.ftype = some .endFrame ∧ h.payloadLen.toNat ≠ 0)) :
    ∃ e, checkHeader cap expectedSeq h = .error e := by
  cases hres : checkHeader cap expectedSeq h with
  | error e => exact ⟨e, rfl⟩
  | ok ft =>
    exfalso
    have ⟨hm, hft, hfl, hrv, hseq, hcap, hc, hs, he⟩ := header_check_sound hres
    rcases bad with hm' | hft' | hfl' | hrv' | hseq' | hcap' | ⟨hfc, hlc⟩ | ⟨hfs, hls⟩ | ⟨hfe, hle⟩
    · exact hm' hm
    · rw [hft'] at hft; cases hft
    · exact hfl' hfl
    · exact hrv' hrv
    · exact hseq' hseq
    · omega
    · rw [hfc] at hft; injection hft with hft'; have := hc hft'.symm; omega
    · rw [hfs] at hft; injection hft with hft'; have := hs hft'.symm; omega
    · rw [hfe] at hft; injection hft with hft'; exact hle (he hft'.symm)

end NeuralSplice.XkvWire
