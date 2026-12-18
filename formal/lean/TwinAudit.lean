import Lean

/- Trusted commands used by verify.py in a fresh module after importing the proofs. -/
namespace TwinAudit
open Lean Elab Command Meta

private def checkAxioms (decl : Name) : CommandElabM Unit := do
  let allowed := [``propext, ``Quot.sound, ``Classical.choice]
  let bad := (← collectAxioms decl).filter (!allowed.contains ·)
  unless bad.isEmpty do
    throwError "{decl} depends on forbidden axioms: {bad}"

-- Check also assumptions hidden in unused helpers, using module ownership (not
-- the declaration namespace). Import-only umbrella modules have no constants.
elab "#twin_module " modId:ident : command => do
  let env ← getEnv
  let mut found := false
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    if modId.getId.isPrefixOf mod then
      found := true
      for n in data.constNames ++ data.extraConstNames do
        match env.find? n with
        | some (.axiomInfo _) => throwError "{mod} declares forbidden axiom {n}"
        | some (.thmInfo _) | some (.defnInfo _) | some (.opaqueInfo _) => checkAxioms n
        | _ => pure ()
  unless found do throwError "no imported module under {modId}"

-- The public umbrella may not silently drop a proof or regression module.
elab "#twin_import " modId:ident : command => do
  unless (← getEnv).header.moduleNames.contains modId.getId do
    throwError "public verifier does not import {modId}"

elab "#twin_check " proofId:ident claimId:ident : command => do
  let env ← getEnv
  let some (.thmInfo thm) := env.find? proofId.getId
    | throwError "expected theorem {proofId}"
  let some (.defnInfo claim) := env.find? claimId.getId
    | throwError "expected frozen proposition {claimId}"
  unless thm.levelParams.length == claim.levelParams.length do
    throwError "universe arity differs: {proofId}, {claimId}"
  let us := claim.levelParams.map Level.param
  let actual := thm.type.instantiateLevelParams thm.levelParams us
  liftTermElabM do
    -- ∀ xs, Claims.goal xs. No textual substitution, no new assumptions.
    let expected ← forallTelescope claim.type fun xs result => do
      unless result.isProp do throwError "{claimId} does not return Prop"
      mkForallFVars xs (mkAppN (mkConst claim.name us) xs)
    unless ← withTransparency .all (isDefEq actual expected) do
      throwError "statement mismatch: {proofId}{indentExpr actual}\ncontract: {claimId}{indentExpr expected}"
  checkAxioms thm.name

end TwinAudit
