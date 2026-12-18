	.text
	.attribute	4, 16
	.attribute	5, "rv64i2p0_m2p0_a2p0_f2p0_d2p0_c2p0"
	.file	"ext.cpp"
	.globl	_Z3runPN2ns4BaseEi              # -- Begin function _Z3runPN2ns4BaseEi
	.p2align	1
	.type	_Z3runPN2ns4BaseEi,@function
_Z3runPN2ns4BaseEi:                     # @_Z3runPN2ns4BaseEi
	.cfi_startproc
# %bb.0:
	addi	sp, sp, -16
	.cfi_def_cfa_offset 16
	sd	ra, 8(sp)                       # 8-byte Folded Spill
	.cfi_offset ra, -8
.LBB0_1:                                # Label of block must be emitted
	auipc	a2, %got_pcrel_hi(_ZN2ns7counterE)
	ld	a2, %pcrel_lo(.LBB0_1)(a2)
	lw	a3, 0(a2)
	addw	a3, a3, a1
	sw	a3, 0(a2)
	ld	a2, 0(a0)
	ld	a2, 0(a2)
	jalr	a2
	call	_ZN2ns4bumpEi@plt
	ld	ra, 8(sp)                       # 8-byte Folded Reload
	addi	sp, sp, 16
	ret
.Lfunc_end0:
	.size	_Z3runPN2ns4BaseEi, .Lfunc_end0-_Z3runPN2ns4BaseEi
	.cfi_endproc
                                        # -- End function
	.globl	_Z4addrv                        # -- Begin function _Z4addrv
	.p2align	1
	.type	_Z4addrv,@function
_Z4addrv:                               # @_Z4addrv
# %bb.0:
.LBB1_1:                                # Label of block must be emitted
	auipc	a0, %got_pcrel_hi(_ZN2ns7counterE)
	ld	a0, %pcrel_lo(.LBB1_1)(a0)
	ret
.Lfunc_end1:
	.size	_Z4addrv, .Lfunc_end1-_Z4addrv
                                        # -- End function
	.ident	"Debian clang version 14.0.6"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym _ZN2ns7counterE
