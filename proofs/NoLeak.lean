structure Run where
  day : Nat
  rank : Nat

/-- 予想日 d より前の成績だけを取り出す -/
def past (d : Nat) (runs : List Run) : List Run :=
  runs.filter (fun r => r.day < d)

/-- d 日以降の成績だけを、好きなように書き換える -/
def rewriteFuture (d : Nat) (f : Run → Nat) (r : Run) : Run :=
  if r.day < d then r else { r with rank := f r }

/-- 未来をどう書き換えても、どんな計算 g の結果も変わらない -/
theorem no_leak {α : Type} (g : List Run → α) (d : Nat)
    (f : Run → Nat) (runs : List Run) :
    g (past d (runs.map (rewriteFuture d f))) = g (past d runs) := by
  congr 1
  induction runs with
  | nil => rfl
  | cons r rs ih =>
    simp only [past] at ih ⊢
    by_cases h : r.day < d <;>
      simp [rewriteFuture, h, ih]

#print axioms no_leak
#eval past 3 [⟨1, 5⟩, ⟨2, 1⟩, ⟨3, 9⟩] |>.map (·.rank)
