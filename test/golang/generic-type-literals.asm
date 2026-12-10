main.First[go.shape.struct { X int }] STEXT dupok nosplit size=17 args=0x20 locals=0x0 funcid=0x0 align=0x0
	0x0000 00000 (./example.go:12)	TEXT	main.First[go.shape.struct { X int }](SB), DUPOK|NOSPLIT|NOFRAME|ABIInternal, $0-32
	0x0000 00000 (./example.go:12)	MOVQ	BX, main.s+16(FP)
	0x0005 00005 (./example.go:12)	FUNCDATA	$0, gclocals·Ih7UaEzxol4qYE7mnpMg6w==(SB)
	0x0005 00005 (./example.go:12)	FUNCDATA	$1, gclocals·J26BEvPExEQhJvjp9E8Whg==(SB)
	0x0005 00005 (./example.go:12)	FUNCDATA	$5, main.First[go.shape.struct { X int }].arginfo1(SB)
	0x0005 00005 (./example.go:12)	FUNCDATA	$6, main.First[go.shape.struct { X int }].argliveinfo(SB)
	0x0005 00005 (./example.go:12)	PCDATA	$3, $1
	0x0005 00005 (./example.go:13)	TESTQ	CX, CX
	0x0008 00008 (./example.go:13)	JNE	13
	0x000a 00010 (./example.go:15)	XORL	AX, AX
	0x000c 00012 (./example.go:15)	RET
	0x000d 00013 (./example.go:17)	MOVQ	(BX), AX
	0x0010 00016 (./example.go:17)	RET
	0x0000 48 89 5c 24 10 48 85 c9 75 03 31 c0 c3 48 8b 03  H.\$.H..u.1..H..
	0x0010 c3                                               .
main.First[go.shape.struct { A int; B int }] STEXT dupok nosplit size=24 args=0x20 locals=0x0 funcid=0x0 align=0x0
	0x0000 00000 (./example.go:12)	TEXT	main.First[go.shape.struct { A int; B int }](SB), DUPOK|NOSPLIT|NOFRAME|ABIInternal, $0-32
	0x0000 00000 (./example.go:12)	MOVQ	BX, main.s+16(FP)
	0x0005 00005 (./example.go:12)	FUNCDATA	$0, gclocals·Ih7UaEzxol4qYE7mnpMg6w==(SB)
	0x0005 00005 (./example.go:12)	FUNCDATA	$1, gclocals·J26BEvPExEQhJvjp9E8Whg==(SB)
	0x0005 00005 (./example.go:12)	FUNCDATA	$5, main.First[go.shape.struct { A int; B int }].arginfo1(SB)
	0x0005 00005 (./example.go:12)	FUNCDATA	$6, main.First[go.shape.struct { A int; B int }].argliveinfo(SB)
	0x0005 00005 (./example.go:12)	PCDATA	$3, $1
	0x0005 00005 (./example.go:13)	TESTQ	CX, CX
	0x0008 00008 (./example.go:13)	JNE	16
	0x000a 00010 (./example.go:15)	XORL	AX, AX
	0x000c 00012 (./example.go:15)	MOVQ	AX, BX
	0x000f 00015 (./example.go:15)	RET
	0x0010 00016 (./example.go:17)	MOVQ	(BX), AX
	0x0013 00019 (./example.go:17)	MOVQ	8(BX), BX
	0x0017 00023 (./example.go:17)	RET
	0x0000 48 89 5c 24 10 48 85 c9 75 06 31 c0 48 89 c3 c3  H.\$.H..u.1.H...
	0x0010 48 8b 03 48 8b 5b 08 c3                          H..H.[..
main.First[go.shape.struct { X int }].arginfo1 SRODATA static dupok size=9
	0x0000 fe 08 08 10 08 18 08 fd ff                       .........
main.First[go.shape.struct { X int }].argliveinfo SRODATA static dupok size=2
	0x0000 00 00                                            ..
main.First[go.shape.struct { A int; B int }].arginfo1 SRODATA static dupok size=9
	0x0000 fe 08 08 10 08 18 08 fd ff                       .........
main.First[go.shape.struct { A int; B int }].argliveinfo SRODATA static dupok size=2
	0x0000 00 00                                            ..
