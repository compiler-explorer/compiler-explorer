public class Counter {
  private final int count;

  public static Counter zero();
         0: getstatic     #18                 // Field Counter$.MODULE$:LCounter$;
         3: invokevirtual #20                 // Method Counter$.zero:()LCounter;
         6: areturn


  public int count();
line 1:         0: aload_0
line 1:         1: getfield      #23                 // Field count:I
line 1:         4: ireturn

      LocalVariableTable:
        Start  Length  Slot  Name   Signature
            0       5     0  this   LCounter;

  public Counter next();
line 2:         0: new           #2                  // class Counter
line 2:         3: dup
line 2:         4: aload_0
line 2:         5: invokevirtual #28                 // Method count:()I
line 2:         8: iconst_1
line 2:         9: iadd
line 2:        10: invokespecial #32                 // Method "<init>":(I)V
line 2:        13: areturn

      LocalVariableTable:
        Start  Length  Slot  Name   Signature
            0      14     0  this   LCounter;

  public Counter(int);
line 1:         0: aload_0
line 1:         1: iload_1
line 1:         2: putfield      #23                 // Field count:I
line 1:         5: aload_0
line 1:         6: invokespecial #35                 // Method java/lang/Object."<init>":()V
line 1:         9: return

      LocalVariableTable:
        Start  Length  Slot  Name   Signature
            0      10     0  this   LCounter;
            0      10     1 count   I
}
