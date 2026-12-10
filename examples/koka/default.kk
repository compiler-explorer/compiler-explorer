// Type your code here, or load an example.
pub fun sum-squares(xs : list<int>) : int
  match xs
    Nil -> 0
    Cons(x, rest) -> x * x + sum-squares(rest)

pub fun main()
  println(sum-squares([1, 2, 3, 4]))
