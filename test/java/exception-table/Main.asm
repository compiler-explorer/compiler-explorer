Compiled from "example.java"
class Main {
  Main();
    Code:
         0: aload_0
         1: invokespecial #1                  // Method java/lang/Object."<init>":()V
         4: return
      LineNumberTable:
        line 1: 0

  static int parse(java.lang.String);
    Code:
         0: aload_0
         1: invokestatic  #7                  // Method java/lang/Integer.parseInt:(Ljava/lang/String;)I
         4: istore_1
         5: getstatic     #13                 // Field java/lang/System.out:Ljava/io/PrintStream;
         8: ldc           #19                 // String done
        10: invokevirtual #21                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
        13: iload_1
        14: ireturn
        15: astore_1
        16: iconst_m1
        17: istore_2
        18: getstatic     #13                 // Field java/lang/System.out:Ljava/io/PrintStream;
        21: ldc           #19                 // String done
        23: invokevirtual #21                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
        26: iload_2
        27: ireturn
        28: astore_3
        29: getstatic     #13                 // Field java/lang/System.out:Ljava/io/PrintStream;
        32: ldc           #19                 // String done
        34: invokevirtual #21                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
        37: aload_3
        38: athrow
      Exception table:
         from    to  target type
             0     5    15   Class java/lang/NumberFormatException
             0     5    28   any
            15    18    28   any
      LineNumberTable:
        line 4: 0
        line 8: 5
        line 4: 13
        line 5: 15
        line 6: 16
        line 8: 18
        line 6: 26
        line 8: 28
        line 9: 37

  static int square(int);
    Code:
         0: iload_0
         1: iload_0
         2: imul
         3: ireturn
      LineNumberTable:
        line 13: 0
}
