import NeuralSplice.Specs.XkvWire
import NeuralSplice.Proofs.XkvWire.header_check_sound

namespace NeuralSplice.XkvWire

theorem step_enforces_automaton (cfg : StreamConfig) (st : RecState)
    (hdr : RawHeader) (payload : List UInt8)
    (bad : st.done = true ∨
           (st.haveDesc = false ∧ hdr.ftype ≠ FType.descriptor.toUInt8) ∨
           (st.haveDesc = true ∧ hdr.ftype = FType.descriptor.toUInt8) ∨
           (st.haveDesc = true ∧ hdr.ftype = FType.tokens.toUInt8 ∧
            (st.sawTokens = true ∨ st.sawBody = true))) :
    ∃ e, stepFrame cfg st hdr payload = .error e := by
  cases hres : stepFrame cfg st hdr payload with
  | error e => exact ⟨e, rfl⟩
  | ok st' =>
    exfalso
    unfold stepFrame at hres
    split at hres
    · cases hres
    · rename_i hnotdone
      dsimp only at hres
      cases hchk : checkHeader (if st.haveDesc then cfg.maxPayload else maxDescriptorBytes) st.seq hdr with
      | error e => rw [hchk] at hres; cases hres
      | ok ft =>
        rw [hchk] at hres
        dsimp only at hres
        have ⟨_, hft, _, _, _, _, _, _, _⟩ := header_check_sound hchk
        split at hres
        · cases hres
        · split at hres
          · cases hres
          · rcases bad with hdone | ⟨hnd, hne⟩ | ⟨hd, heq⟩ | ⟨hd, heq, hsaw⟩
            · exact hnotdone hdone
            · rw [hnd] at hres
              cases ft with
              | descriptor =>
                have : hdr.ftype = 1 := by
                  unfold FType.ofUInt8 at hft
                  split at hft <;> simp_all
                exact hne this
              | tokens | chunk | endFrame | state => cases hres
            · rw [hd] at hres
              have hftDesc : ft = .descriptor := by
                rw [heq] at hft; simp [FType.toUInt8, FType.ofUInt8] at hft; exact hft.symm
              subst hftDesc
              cases hres
            · rw [hd] at hres
              have hftTok : ft = .tokens := by
                rw [heq] at hft; simp [FType.toUInt8, FType.ofUInt8] at hft; exact hft.symm
              subst hftTok
              have htb : (st.sawTokens || st.sawBody) = true := by
                rcases hsaw with hs1 | hs2
                · simp [hs1]
                · simp [hs2]
              simp [htb] at hres

end NeuralSplice.XkvWire
