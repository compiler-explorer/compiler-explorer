main.Sum STEXT size=104 args=0x10 locals=0x0 funcid=0x0 align=0x0 leaf
	0x0000 00000 (./example.go:3)	TEXT	main.Sum(SB), LEAF|NOFRAME|ABIInternal, $-4-16
	0x0000 00000 (./example.go:3)	FUNCDATA	$0, gclocals·kX4bwiXK7mpLFRO/ju1zqQ==(SB)
	0x0000 00000 (./example.go:3)	FUNCDATA	$1, gclocals·YeUK6n5S8X3IB0iLvWMeNg==(SB)
	0x0000 00000 (./example.go:3)	FUNCDATA	$5, main.Sum.arginfo1(SB)
	0x0000 00000 (./example.go:5)	MOVW	main.xs(FP), R1
	0x0004 00004 (./example.go:5)	MOVW	main.xs+4(FP), R2
	0x0008 00008 (./example.go:5)	MOVW	$0, R3
	0x000c 00012 (./example.go:5)	JMP	36
	0x0010 00016 (./example.go:5)	NOOP
	0x0014 00020 (./example.go:5)	ADDU	$4, R4, R4
	0x0018 00024 (./example.go:5)	ADDU	$-1, R2, R2
	0x001c 00028 (./example.go:5)	MOVW	R1, R3
	0x0020 00032 (./example.go:5)	MOVW	R4, R1
	0x0024 00036 (./example.go:5)	BLEZ	R2, 92
	0x0028 00040 (./example.go:5)	NOOP
	0x002c 00044 (./example.go:5)	MOVW	R1, R4
	0x0030 00048 (./example.go:5)	MOVW	(R1), R1
	0x0034 00052 (./example.go:6)	MOVW	$10, R5
	0x0038 00056 (./example.go:6)	SGT	R1, R5, R6
	0x003c 00060 (./example.go:6)	BEQ	R6, 80
	0x0040 00064 (./example.go:6)	NOOP
	0x0044 00068 (./example.go:7)	ADDU	R3, R1, R1
	0x0048 00072 (./example.go:7)	JMP	20
	0x004c 00076 (./example.go:7)	NOOP
	0x0050 00080 (./example.go:9)	SUBU	R1, R3, R1
	0x0054 00084 (./example.go:9)	JMP	20
	0x0058 00088 (./example.go:9)	NOOP
	0x005c 00092 (./example.go:12)	MOVW	R3, main.~r0+12(FP)
	0x0060 00096 (./example.go:12)	JMP	(R31)
	0x0064 00100 (./example.go:12)	NOOP
	0x0000 8f a1 00 04 8f a2 00 08 00 00 18 25 10 00 00 05  ...........%....
	0x0010 00 00 00 00 24 84 00 04 24 42 ff ff 00 01 18 25  ....$...$B.....%
	0x0020 00 04 08 25 18 40 00 0d 00 00 00 00 00 01 20 25  ...%.@........ %
	0x0030 8c 21 00 00 24 05 00 0a 00 a1 30 2a 10 c0 00 04  .!..$.....0*....
	0x0040 00 00 00 00 00 23 08 21 10 00 ff f2 00 00 00 00  .....#.!........
	0x0050 00 61 08 23 10 00 ff ef 00 00 00 00 af a3 00 10  .a.#............
	0x0060 03 e0 00 08 00 00 00 00                          ........
