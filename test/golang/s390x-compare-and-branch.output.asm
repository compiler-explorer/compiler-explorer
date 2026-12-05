	.file 1 "./example.go"
	.loc 1 3 0
TEXT	main.Sum(SB), NOSPLIT|LEAF|NOFRAME|ABIInternal, $0-24
	MOVD	R2, main.xs(FP)
	FUNCDATA	$0, gclocals·kX4bwiXK7mpLFRO/ju1zqQ==(SB)
	FUNCDATA	$1, gclocals·YeUK6n5S8X3IB0iLvWMeNg==(SB)
	FUNCDATA	$5, main.Sum.arginfo1(SB)
	FUNCDATA	$6, main.Sum.argliveinfo(SB)
	PCDATA	$3, $1
	.loc 1 5 0
	MOVD	$0, R0
	JMP	main_Sum_pc24
main_Sum_pc14:
	ADD	$8, R1, R2
	ADD	$-1, R3, R3
main_Sum_pc24:
	CGIJ	$12, R3, $0, main_Sum_pc62
	MOVD	R2, R1
	MOVD	(R2), R4
	.loc 1 6 0
	CGIJ	$12, R4, $10, main_Sum_pc54
	.loc 1 7 0
	ADD	R0, R4, R0
	JMP	main_Sum_pc14
main_Sum_pc54:
	.loc 1 9 0
	SUB	R4, R0
	JMP	main_Sum_pc14
main_Sum_pc62:
	.loc 1 12 0
	MOVD	R0, R2
	JMP	R14
