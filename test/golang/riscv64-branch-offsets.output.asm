	.file 1 "./example.go"
	.loc 1 3 0
TEXT	main.Sum(SB), LEAF|NOFRAME|ABIInternal, $0-24
	MOV	X10, main.xs+8(FP)
	FUNCDATA	$0, gclocals·wvjpxkknJ4nY1JtrArJJaw==(SB)
	FUNCDATA	$1, gclocals·J26BEvPExEQhJvjp9E8Whg==(SB)
	FUNCDATA	$5, main.Sum.arginfo1(SB)
	FUNCDATA	$6, main.Sum.argliveinfo(SB)
	PCDATA	$3, $1
	MOV	$0, X5
	.loc 1 5 0
	JAL	X0, main_Sum_pc14
main_Sum_pc8:
	ADDI	$8, X6, X10
	ADDI	$-1, X11, X11
main_Sum_pc14:
	BLEZ	X11, main_Sum_pc44
	MOV	X10, X6
	MOV	(X10), X7
	.loc 1 6 0
	MOV	$10, X8
	BGE	X8, X7, main_Sum_pc36
	.loc 1 7 0
	ADD	X5, X7, X5
	JAL	X0, main_Sum_pc8
main_Sum_pc36:
	.loc 1 9 0
	SUB	X7, X5, X5
	JAL	X0, main_Sum_pc8
main_Sum_pc44:
	.loc 1 12 0
	MOV	X5, X10
	JALR	X0, X1
