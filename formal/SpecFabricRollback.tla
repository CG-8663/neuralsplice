-------------------------- MODULE SpecFabricRollback --------------------------
(***************************************************************************)
(* Greedy speculative decoding split across a draft host and a verify host *)
(* (spec-fabric SF1, lock-step). Each step the draft side sends up to Depth *)
(* proposed tokens under a step id. The verify side runs them through its   *)
(* KV cache, accepts the longest prefix that matches its own greedy tokens, *)
(* appends its next token, and rolls the cache back to the accepted prefix. *)
(* The draft side applies the verdict and rolls its own cache back the same *)
(* way. A retransmitted step is answered from the verdict cache, never      *)
(* re-applied, and a verdict for a settled step is ignored.                 *)
(*                                                                         *)
(* The draft model is arbitrary: every proposal is possible. The target is *)
(* any greedy model: `ref` is its output from the prompt, and a cache that  *)
(* has left `ref` may yield any token.                                      *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS Vocab, MaxLen, Depth, MaxResends, RollbackBug, DedupBug, StaleVerdictBug

ASSUME /\ Vocab # {}
       /\ MaxLen \in Nat \ {0}
       /\ Depth \in Nat
       /\ MaxResends \in Nat
       /\ RollbackBug \in BOOLEAN
       /\ DedupBug \in BOOLEAN
       /\ StaleVerdictBug \in BOOLEAN

VARIABLES
    ref,      \* the target's greedy output from the prompt
    dctx,     \* draft side: committed tokens
    dkv,      \* draft side: tokens held in the draft engine's KV cache
    pending,  \* draft side: the step awaiting its verdict, or Idle
    nextId,   \* draft side: id of the next step
    vctx,     \* verify side: committed tokens
    vkv,      \* verify side: tokens held in the verify engine's KV cache
    last,     \* verify side: the last applied step id and its verdict
    c2s,      \* draft -> verify messages, in order
    s2c,      \* verify -> draft messages, in order
    resends   \* retransmissions so far

vars == <<ref, dctx, dkv, pending, nextId, vctx, vkv, last, c2s, s2c, resends>>

Idle == [id |-> 0, tokens |-> <<>>]
Min(a, b) == IF a < b THEN a ELSE b
IsPrefix(s, t) == Len(s) <= Len(t) /\ SubSeq(t, 1, Len(s)) = s
SeqsUpTo(n) == UNION {[1..k -> Vocab] : k \in 0..n}

\* Committed tokens a cache has not run yet are fed before new work.
CatchUp(kv, ctx) == kv \o SubSeq(ctx, Len(kv) + 1, Len(ctx))

TargetNext(kv) == IF IsPrefix(kv, ref) /\ Len(kv) < MaxLen THEN {ref[Len(kv) + 1]} ELSE Vocab

\* The target's token after the cache and after each proposed token.
Scores(kv, p) == {t \in [1..Len(p) + 1 -> Vocab] :
                    \A i \in 1..Len(p) + 1 : t[i] \in TargetNext(kv \o SubSeq(p, 1, i - 1))}

Accepted(p, t) == CHOOSE n \in 0..Len(p) :
                    /\ \A i \in 1..n : p[i] = t[i]
                    /\ n = Len(p) \/ p[n + 1] # t[n + 1]

Init ==
    /\ ref \in [1..MaxLen -> Vocab]
    /\ dctx = <<>>
    /\ dkv = <<>>
    /\ pending = Idle
    /\ nextId = 1
    /\ vctx = <<>>
    /\ vkv = <<>>
    /\ last = [id |-> 0, n |-> 0, bonus |-> CHOOSE v \in Vocab : TRUE]
    /\ c2s = <<>>
    /\ s2c = <<>>
    /\ resends = 0

Propose ==
    /\ pending = Idle
    /\ Len(dctx) < MaxLen
    /\ \E p \in SeqsUpTo(Min(Depth, MaxLen - Len(dctx) - 1)) :
          LET step == [id |-> nextId, tokens |-> p] IN
          /\ pending' = step
          /\ dkv' = CatchUp(dkv, dctx) \o p
          /\ c2s' = Append(c2s, step)
    /\ nextId' = nextId + 1
    /\ UNCHANGED <<ref, dctx, vctx, vkv, last, s2c, resends>>

Retransmit ==
    /\ pending # Idle
    /\ resends < MaxResends
    /\ c2s' = Append(c2s, pending)
    /\ resends' = resends + 1
    /\ UNCHANGED <<ref, dctx, dkv, pending, nextId, vctx, vkv, last, s2c>>

Verify ==
    /\ c2s # <<>>
    /\ LET step == Head(c2s) IN
       IF step.id = last.id /\ ~DedupBug
       THEN /\ s2c' = Append(s2c, last)
            /\ UNCHANGED <<vctx, vkv, last>>
       ELSE LET base == CatchUp(vkv, vctx) IN
            \E t \in Scores(base, step.tokens) :
               LET n == Accepted(step.tokens, t)
                   kept == Len(vctx) + n + (IF RollbackBug /\ n < Len(step.tokens) THEN 1 ELSE 0)
                   verdict == [id |-> step.id, n |-> n, bonus |-> t[n + 1]]
               IN /\ vkv' = SubSeq(base \o step.tokens, 1, kept)
                  /\ vctx' = vctx \o SubSeq(step.tokens, 1, n) \o <<t[n + 1]>>
                  /\ last' = verdict
                  /\ s2c' = Append(s2c, verdict)
    /\ c2s' = Tail(c2s)
    /\ UNCHANGED <<ref, dctx, dkv, pending, nextId, resends>>

Apply ==
    /\ s2c # <<>>
    /\ LET verdict == Head(s2c)
           n == Min(verdict.n, Len(pending.tokens))
       IN IF pending # Idle /\ (verdict.id = pending.id \/ StaleVerdictBug)
          THEN /\ dctx' = dctx \o SubSeq(pending.tokens, 1, n) \o <<verdict.bonus>>
               /\ dkv' = SubSeq(dkv, 1, Len(dctx) + n)
               /\ pending' = Idle
          ELSE UNCHANGED <<dctx, dkv, pending>>
    /\ s2c' = Tail(s2c)
    /\ UNCHANGED <<ref, nextId, vctx, vkv, last, c2s, resends>>

Done == Len(dctx) = MaxLen /\ pending = Idle /\ c2s = <<>> /\ s2c = <<>>

Next == Propose \/ Retransmit \/ Verify \/ Apply \/ (Done /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars /\ WF_vars(Propose) /\ WF_vars(Verify) /\ WF_vars(Apply)

-----------------------------------------------------------------------------

TypeOK ==
    /\ ref \in [1..MaxLen -> Vocab]
    /\ {dctx, dkv, vctx, vkv} \subseteq Seq(Vocab)
    /\ pending \in [id : Nat, tokens : Seq(Vocab)]
    /\ nextId \in Nat \ {0}
    /\ last \in [id : Nat, n : Nat, bonus : Vocab]
    /\ c2s \in Seq([id : Nat, tokens : Seq(Vocab)])
    /\ s2c \in Seq([id : Nat, n : Nat, bonus : Vocab])
    /\ resends \in 0..MaxResends

\* Lossless: both sides only ever commit the target's own greedy tokens.
DraftLossless == IsPrefix(dctx, ref)
VerifyLossless == IsPrefix(vctx, ref)

\* Rollback: no cache keeps a token that was not committed.
VerifyCacheCommitted == IsPrefix(vkv, vctx)
DraftCacheCommitted == IF pending = Idle THEN IsPrefix(dkv, dctx) ELSE dkv = dctx \o pending.tokens

\* Once nothing is in flight, both sides hold the same output.
QuietAgreement == (pending = Idle /\ c2s = <<>> /\ s2c = <<>>) => dctx = vctx

\* Every step commits at least one token, so generation finishes.
Finishes == <>Done
=============================================================================
