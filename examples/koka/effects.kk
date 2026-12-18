// `ask` is an effect: its meaning comes from the handler around the call.
effect ask
  ctl ask() : int

fun add-twice() : ask int
  ask() + ask()

pub fun main()
  with ctl ask() resume(21)
  println(add-twice())
