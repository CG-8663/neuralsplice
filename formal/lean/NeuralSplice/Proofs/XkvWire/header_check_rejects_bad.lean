import NeuralSplice.Specs.XkvWire
import NeuralSplice.Proofs.XkvWire.header_check_sound

namespace NeuralSplice.XkvWire

theorem header_check_rejects_bad (cap expectedSeq : Nat) (h : RawHeader)
    (bad : h.magic ≠ magicBytes ∨ FType.ofUInt8 h.ftype = none ∨ h.flags ≠ 0 ∨
           h.reserved ≠ 0 ∨ h.seq.toNat ≠ expectedSeq ∨ h.payloadLen.toNat > cap) :
    ∃ e, checkHeader cap expectedSeq h = .error e := by
  cases hres : checkHeader cap expectedSeq h with
  | error e => exact ⟨e, rfl⟩
  | ok ft =>
    exfalso
    have ⟨hm, hft, hfl, hrv, hseq, hcap, _, _, _⟩ := header_check_sound hres
    rcases bad with hm' | hft' | hfl' | hrv' | hseq' | hcap'
    · exact hm' hm
    · rw [hft'] at hft; cases hft
    · exact hfl' hfl
    · exact hrv' hrv
    · exact hseq' hseq
    · omega

end NeuralSplice.XkvWire
