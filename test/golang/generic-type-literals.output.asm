	.file 1 "./example.go"
	.loc 1 12 0
TEXT	main.First[go.shape.struct { X int }](SB), DUPOK|NOSPLIT|NOFRAME|ABIInternal, $0-32
	MOVQ	BX, main.s+16(FP)
	FUNCDATA	$0, gclocals·Ih7UaEzxol4qYE7mnpMg6w==(SB)
	FUNCDATA	$1, gclocals·J26BEvPExEQhJvjp9E8Whg==(SB)
	FUNCDATA	$5, main.First[go.shape.struct { X int }].arginfo1(SB)
	FUNCDATA	$6, main.First[go.shape.struct { X int }].argliveinfo(SB)
	PCDATA	$3, $1
	.loc 1 13 0
	TESTQ	CX, CX
	JNE	main_First[go_shape_struct_X_int_]_pc13
	.loc 1 15 0
	XORL	AX, AX
	RET
main_First[go_shape_struct_X_int_]_pc13:
	.loc 1 17 0
	MOVQ	(BX), AX
	RET
	.loc 1 12 0
TEXT	main.First[go.shape.struct { A int; B int }](SB), DUPOK|NOSPLIT|NOFRAME|ABIInternal, $0-32
	MOVQ	BX, main.s+16(FP)
	FUNCDATA	$0, gclocals·Ih7UaEzxol4qYE7mnpMg6w==(SB)
	FUNCDATA	$1, gclocals·J26BEvPExEQhJvjp9E8Whg==(SB)
	FUNCDATA	$5, main.First[go.shape.struct { A int; B int }].arginfo1(SB)
	FUNCDATA	$6, main.First[go.shape.struct { A int; B int }].argliveinfo(SB)
	PCDATA	$3, $1
	.loc 1 13 0
	TESTQ	CX, CX
	JNE	main_First[go_shape_struct_A_int_B_int_]_pc16
	.loc 1 15 0
	XORL	AX, AX
	MOVQ	AX, BX
	RET
main_First[go_shape_struct_A_int_B_int_]_pc16:
	.loc 1 17 0
	MOVQ	(BX), AX
	MOVQ	8(BX), BX
	RET
