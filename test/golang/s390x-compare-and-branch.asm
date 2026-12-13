main.Sum STEXT nosplit size=80 args=0x18 locals=0x0 funcid=0x0 align=0x0 leaf
	0x0000 00000 (./example.go:3)	TEXT	main.Sum(SB), NOSPLIT|LEAF|NOFRAME|ABIInternal, $0-24
	0x0000 00000 (./example.go:3)	MOVD	R2, main.xs(FP)
	0x0006 00006 (./example.go:3)	FUNCDATA	$0, gclocals·kX4bwiXK7mpLFRO/ju1zqQ==(SB)
	0x0006 00006 (./example.go:3)	FUNCDATA	$1, gclocals·YeUK6n5S8X3IB0iLvWMeNg==(SB)
	0x0006 00006 (./example.go:3)	FUNCDATA	$5, main.Sum.arginfo1(SB)
	0x0006 00006 (./example.go:3)	FUNCDATA	$6, main.Sum.argliveinfo(SB)
	0x0006 00006 (./example.go:3)	PCDATA	$3, $1
	0x0006 00006 (./example.go:5)	MOVD	$0, R0
	0x000a 00010 (./example.go:5)	JMP	24
	0x000e 00014 (./example.go:5)	ADD	$8, R1, R2
	0x0014 00020 (./example.go:5)	ADD	$-1, R3, R3
	0x0018 00024 (./example.go:5)	CGIJ	$12, R3, $0, 62
	0x001e 00030 (./example.go:5)	MOVD	R2, R1
	0x0022 00034 (./example.go:5)	MOVD	(R2), R4
	0x0028 00040 (./example.go:6)	CGIJ	$12, R4, $10, 54
	0x002e 00046 (./example.go:7)	ADD	R0, R4, R0
	0x0032 00050 (./example.go:7)	JMP	14
	0x0036 00054 (./example.go:9)	SUB	R4, R0
	0x003a 00058 (./example.go:9)	JMP	14
	0x003e 00062 (./example.go:12)	MOVD	R0, R2
	0x0042 00066 (./example.go:12)	JMP	R14
	0x0000 e3 20 f0 08 00 24 a7 09 00 00 a7 f4 00 07 ec 21  . ...$.........!
	0x0010 00 08 00 d9 a7 3b ff ff ec 3c 00 13 00 7c b9 04  .....;...<...|..
	0x0020 00 12 e3 40 20 00 00 04 ec 4c 00 07 0a 7c b9 e8  ...@ ....L...|..
	0x0030 00 04 a7 f4 ff ee b9 09 00 04 a7 f4 ff ea b9 04  ................
	0x0040 00 20 07 fe 00 00 00 00 00 00 00 00 00 00 00 00  . ..............
