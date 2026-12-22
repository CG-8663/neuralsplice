import NeuralSplice.Specs.XkvAlign
import NeuralSplice.Proofs.XkvWire.header_check_sound

namespace NeuralSplice.XkvAlign

open NeuralSplice.XkvWire

theorem tokens_word_aligned {cfg : StreamConfig} {st st' : RecState}
    {hdr : RawHeader} {payload : List UInt8}
    (hft : hdr.ftype = FType.tokens.toUInt8)
    (ok : stepFrame cfg st hdr payload = .ok st') :
    payload.length % 4 = 0 ∧
      (payload.length / 4 = 0 ∨ payload.length / 4 = cfg.nTokens) := by
  unfold stepFrame at ok
  split at ok
  · cases ok
  · dsimp only at ok
    cases hchk : checkHeader (if st.haveDesc then cfg.maxPayload else maxDescriptorBytes) st.seq hdr with
    | error e => rw [hchk] at ok; cases ok
    | ok ft =>
      rw [hchk] at ok
      dsimp only at ok
      have ⟨_, hof, _, _, _, _, _, _, _⟩ := header_check_sound hchk
      have hftEq : ft = .tokens := by
        rw [hft] at hof
        simp [FType.toUInt8, FType.ofUInt8] at hof
        exact hof.symm
      subst hftEq
      split at ok
      · cases ok
      · split at ok
        · cases ok
        · cases hhd : st.haveDesc
          · rw [hhd] at ok; cases ok
          · rw [hhd] at ok
            dsimp only at ok
            split at ok
            · cases ok
            · rename_i hbody
              split at ok
              · cases ok
              · rename_i hmod
                split at ok
                · cases ok
                · rename_i hcount
                  have hlen : payload.length % 4 = 0 := by
                    simp only [bne_iff_ne, Bool.not_eq_true] at hmod
                    omega
                  have himp : 4 ≤ payload.length → payload.length / 4 = cfg.nTokens := by
                    simpa [Bool.not_eq_false, Bool.or_eq_true, beq_iff_eq] using hcount
                  have hdiv : payload.length / 4 = 0 ∨ payload.length / 4 = cfg.nTokens := by
                    by_cases hlt : payload.length < 4
                    · left
                      omega
                    · right
                      exact himp (by omega)
                  exact ⟨hlen, hdiv⟩

end NeuralSplice.XkvAlign
