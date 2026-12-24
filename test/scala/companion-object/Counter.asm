Compiled from "example.scala"
public class Counter {
  private final int count;

  public static Counter zero();
    Code:
         0: getstatic     #18                 // Field Counter$.MODULE$:LCounter$;
         3: invokevirtual #20                 // Method Counter$.zero:()LCounter;
         6: areturn

  public int count();
    Code:
         0: aload_0
         1: getfield      #23                 // Field count:I
         4: ireturn
      LineNumberTable:
        line 1: 0
      LocalVariableTable:
        Start  Length  Slot  Name   Signature
            0       5     0  this   LCounter;

  public Counter next();
    Code:
         0: new           #2                  // class Counter
         3: dup
         4: aload_0
         5: invokevirtual #28                 // Method count:()I
         8: iconst_1
         9: iadd
        10: invokespecial #32                 // Method "<init>":(I)V
        13: areturn
      LineNumberTable:
        line 2: 0
      LocalVariableTable:
        Start  Length  Slot  Name   Signature
            0      14     0  this   LCounter;

  public Counter(int);
    Code:
         0: aload_0
         1: iload_1
         2: putfield      #23                 // Field count:I
         5: aload_0
         6: invokespecial #35                 // Method java/lang/Object."<init>":()V
         9: return
      LineNumberTable:
        line 1: 0
      LocalVariableTable:
        Start  Length  Slot  Name   Signature
            0      10     0  this   LCounter;
            0      10     1 count   I
}
