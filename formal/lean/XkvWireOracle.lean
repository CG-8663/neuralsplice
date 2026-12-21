import NeuralSplice.Specs.XkvWire

open NeuralSplice.XkvWire

private def hexNibble (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

private def parseHexAux : List Char → List UInt8 → Option (List UInt8)
  | [], acc => some acc.reverse
  | c1 :: c2 :: rest, acc =>
    match hexNibble c1, hexNibble c2 with
    | some h, some l => parseHexAux rest (UInt8.ofNat (h * 16 + l) :: acc)
    | _, _ => none
  | _, _ => none

private def parseHex (s : String) : Option (List UInt8) :=
  if s == "-" then some [] else parseHexAux s.toList []

private def parseFmt (s : String) : Option WireFormat :=
  match s.splitOn ":" with
  | ["f32"] => some .f32
  | ["f16"] => some .f16
  | ["bf16"] => some .bf16
  | ["f8e4m3"] => some .f8e4m3
  | ["q8_0"] => some .q8_0
  | ["mlx_affine", g, b, sb] =>
    match g.toNat?, b.toNat?, sb.toNat? with
    | some gn, some bn, some sbn => some (.mlxAffine gn bn sbn)
    | _, _, _ => none
  | _ => none

private def parseNatList (s : String) : Option (List Nat) :=
  if s == "-" then some []
  else (s.splitOn ",").mapM String.toNat?

private def parseStateSpecs (s : String) : Option (List (Nat × Nat)) :=
  if s == "-" then some []
  else (s.splitOn ",").mapM fun item =>
    match item.splitOn ":" with
    | [k, b] =>
      match k.toNat?, b.toNat? with
      | some kn, some bn => some (kn, bn)
      | _, _ => none
    | _ => none

private def parseLayerFormats (s : String) : Option (List (WireFormat × WireFormat)) :=
  if s == "-" then some []
  else (s.splitOn ",").mapM fun item =>
    match item.splitOn "|" with
    | [kf, vf] =>
      match parseFmt kf, parseFmt vf with
      | some k, some v => some (k, v)
      | _, _ => none
    | _ => none

private def errName : WireErr → String
  | .truncated => "truncated"
  | .badHeader => "badHeader"
  | .badCrc => "badCrc"
  | .needDescriptor => "needDescriptor"
  | .duplicateDescriptor => "duplicateDescriptor"
  | .unexpectedTokens => "unexpectedTokens"
  | .badTokensLen => "badTokensLen"
  | .badChunkHead => "badChunkHead"
  | .badChunkLen => "badChunkLen"
  | .badState => "badState"
  | .badStateLen => "badStateLen"
  | .frameAfterEnd => "frameAfterEnd"
  | .trailingBytes => "trailingBytes"
  | .badTiling => "badTiling"
  | .missingState => "missingState"

private def stripCr (s : String) : String :=
  if s.endsWith "\r" then (s.dropEnd 1).toString else s

private def evalLine (line : String) : String :=
  let parts := (stripCr line).splitOn "\t"
  match parts with
  | [nL, nH, dK, dV, nT, wS, kF, vF, lFs, sLs, sSs, hex] =>
    match nL.toNat?, nH.toNat?, dK.toNat?, dV.toNat?, nT.toNat?, wS.toNat?,
          parseFmt kF, parseFmt vF, parseLayerFormats lFs,
          parseNatList sLs, parseStateSpecs sSs, parseHex hex with
    | some nLayer, some nHeadKv, some headDim, some headDimV, some nTokens, some wireStart,
      some kFmt, some vFmt, some layerFormats, some stateLayers, some stateSpecs, some raw =>
      let cfg : StreamConfig := {
        nLayer, nHeadKv, headDim, headDimV, nTokens, wireStart,
        kFmt, vFmt, layerFormats, stateLayers, stateSpecs
      }
      match recognize cfg raw with
      | .ok _ => "OK"
      | .error e => s!"ERR {errName e}"
    | _, _, _, _, _, _, _, _, _, _, _, _ => "PARSE_ERROR"
  | _ => "PARSE_ERROR"

def main : IO Unit := do
  let stdin ← IO.getStdin
  let input ← stdin.readToEnd
  for line in input.splitOn "\n" do
    let clean := stripCr line
    if !clean.isEmpty then
      IO.println (evalLine clean)
