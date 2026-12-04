	.file 1 "./example.go"
	.loc 1 3 0
TEXT	main.Sum(SB), LEAF|NOFRAME|ABIInternal, $-4-16
	FUNCDATA	$0, gclocals·kX4bwiXK7mpLFRO/ju1zqQ==(SB)
	FUNCDATA	$1, gclocals·YeUK6n5S8X3IB0iLvWMeNg==(SB)
	FUNCDATA	$5, main.Sum.arginfo1(SB)
	.loc 1 5 0
	MOVW	main.xs(FP), R1
	MOVW	main.xs+4(FP), R2
	MOVW	$0, R3
	JMP	main_Sum_pc36
	NOOP
main_Sum_pc20:
	ADDU	$4, R4, R4
	ADDU	$-1, R2, R2
	MOVW	R1, R3
	MOVW	R4, R1
main_Sum_pc36:
	BLEZ	R2, main_Sum_pc92
	NOOP
	MOVW	R1, R4
	MOVW	(R1), R1
	.loc 1 6 0
	MOVW	$10, R5
	SGT	R1, R5, R6
	BEQ	R6, main_Sum_pc80
	NOOP
	.loc 1 7 0
	ADDU	R3, R1, R1
	JMP	main_Sum_pc20
	NOOP
main_Sum_pc80:
	.loc 1 9 0
	SUBU	R1, R3, R1
	JMP	main_Sum_pc20
	NOOP
main_Sum_pc92:
	.loc 1 12 0
	MOVW	R3, main.~r0+12(FP)
	JMP	(R31)
	NOOP
