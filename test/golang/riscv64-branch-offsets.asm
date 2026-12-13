main.Sum STEXT size=50 args=0x18 locals=0x0 funcid=0x0 align=0x0 leaf
	0x0000 00000 (./example.go:3)	TEXT	main.Sum(SB), LEAF|NOFRAME|ABIInternal, $0-24
	0x0000 00000 (./example.go:3)	MOV	X10, main.xs+8(FP)
	0x0002 00002 (./example.go:3)	FUNCDATA	$0, gclocals·wvjpxkknJ4nY1JtrArJJaw==(SB)
	0x0002 00002 (./example.go:3)	FUNCDATA	$1, gclocals·J26BEvPExEQhJvjp9E8Whg==(SB)
	0x0002 00002 (./example.go:3)	FUNCDATA	$5, main.Sum.arginfo1(SB)
	0x0002 00002 (./example.go:3)	FUNCDATA	$6, main.Sum.argliveinfo(SB)
	0x0002 00002 (./example.go:3)	PCDATA	$3, $1
	0x0002 00002 (<unknown line number>)	MOV	$0, X5
	0x0004 00004 (./example.go:5)	JAL	X0, $10
	0x0008 00008 (./example.go:5)	ADDI	$8, X6, X10
	0x000c 00012 (./example.go:5)	ADDI	$-1, X11, X11
	0x000e 00014 (./example.go:5)	BLEZ	X11, $30
	0x0012 00018 (./example.go:5)	MOV	X10, X6
	0x0014 00020 (./example.go:5)	MOV	(X10), X7
	0x0018 00024 (./example.go:6)	MOV	$10, X8
	0x001a 00026 (./example.go:6)	BGE	X8, X7, $10
	0x001e 00030 (./example.go:7)	ADD	X5, X7, X5
	0x0020 00032 (./example.go:7)	JAL	X0, $-24
	0x0024 00036 (./example.go:9)	SUB	X7, X5, X5
	0x0028 00040 (./example.go:9)	JAL	X0, $-32
	0x002c 00044 (./example.go:12)	MOV	X5, X10
	0x002e 00046 (./example.go:12)	JALR	X0, X1
	0x0000 2a e4 81 42 6f 00 a0 00 13 05 83 00 fd 15 63 5f  *..Bo.........c_
	0x0010 b0 00 2a 83 83 33 05 00 29 44 63 55 74 00 9e 92  ..*..3..)DcUt...
	0x0020 6f f0 9f fe b3 82 72 40 6f f0 1f fe 16 85 67 80  o.....r@o.....g.
	0x0030 00 00                                            ..
