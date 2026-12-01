# Type your code here, or load an example.
square : I32 -> I32
square = |num| num * num

main! = |_| {
    echo!("${square(5).to_str()}")
    Ok({})
}
