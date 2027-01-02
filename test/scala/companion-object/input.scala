class Counter(val count: Int) {
  def next: Counter = new Counter(count + 1)
}

object Counter {
  def zero: Counter = new Counter(0)
}
