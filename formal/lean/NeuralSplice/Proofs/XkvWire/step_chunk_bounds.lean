import NeuralSplice.Specs.XkvWire
import NeuralSplice.Proofs.XkvWire.header_check_sound

namespace NeuralSplice.XkvWire

theorem step_chunk_bounds {cfg : StreamConfig} {st st' : RecState}
    {hdr : RawHeader} {payload : List UInt8}
    (hft : hdr.ftype = FType.chunk.toUInt8)
    (ok : stepFrame cfg st hdr payload = .ok st') :
    ∃ ch,
      parseChunkHead (payload.take chunkHeadSize) = some ch ∧
      ch.res0 = 0 ∧ ch.res1 = 0 ∧
      ch.layer.toNat < cfg.nLayer ∧ ch.which.toNat < 2 ∧
      ch.tokenCount.toNat > 0 ∧
      ch.tokenStart.toNat + ch.tokenCount.toNat ≤ cfg.nTokens ∧
      payload.length = chunkHeadSize +
        payloadBytes (cfg.layerFormat ch.which.toNat ch.layer.toNat)
          cfg.nHeadKv ch.tokenCount.toNat (cfg.dimFor ch.which.toNat) := by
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
      have hftEq : ft = .chunk := by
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
            cases hch : parseChunkHead (payload.take chunkHeadSize) with
            | none => rw [hch] at ok; cases ok
            | some ch =>
              rw [hch] at ok
              dsimp only at ok
              split at ok
              · cases ok
              · rename_i hbad
                split at ok
                · cases ok
                · rename_i hlen
                  simp only [Bool.or_eq_true, bne_iff_ne, beq_iff_eq,
                    decide_eq_true_eq, not_or] at hbad hlen
                  rcases hbad with ⟨⟨⟨⟨⟨hr0, hr1⟩, hlay⟩, hwh⟩, htc⟩, hts⟩
                  exact ⟨ch, rfl, Decidable.of_not_not hr0, Decidable.of_not_not hr1,
                    by omega, by omega, by omega, by omega, Decidable.of_not_not hlen⟩

end NeuralSplice.XkvWire
