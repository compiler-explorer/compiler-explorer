	.arch armv8-a
	.file	"ext.cpp"
	.text
	.align	2
	.global	_Z3runPN2ns4BaseEi
	.type	_Z3runPN2ns4BaseEi, %function
_Z3runPN2ns4BaseEi:
.LFB0:
	.cfi_startproc
	stp	x29, x30, [sp, -16]!
	.cfi_def_cfa_offset 16
	.cfi_offset 29, -16
	.cfi_offset 30, -8
	mov	x29, sp
	adrp	x3, :got:_ZN2ns7counterE;ldr	x3, [x3, :got_lo12:_ZN2ns7counterE]
	ldr	w2, [x3]
	add	w2, w2, w1
	str	w2, [x3]
	ldr	x2, [x0]
	ldr	x2, [x2]
	blr	x2
	bl	_ZN2ns4bumpEi
	ldp	x29, x30, [sp], 16
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE0:
	.size	_Z3runPN2ns4BaseEi, .-_Z3runPN2ns4BaseEi
	.align	2
	.global	_Z4addrv
	.type	_Z4addrv, %function
_Z4addrv:
.LFB1:
	.cfi_startproc
	adrp	x0, :got:_ZN2ns7counterE;ldr	x0, [x0, :got_lo12:_ZN2ns7counterE]
	ret
	.cfi_endproc
.LFE1:
	.size	_Z4addrv, .-_Z4addrv
	.ident	"GCC: (GNU) 14.4.0"
	.section	.note.GNU-stack,"",@progbits
