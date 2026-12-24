Compiled from "example.java"
class Main {
  Main();
    Code:
         0: aload_0
         1: invokespecial #1                  // Method java/lang/Object."<init>":()V
         4: return
      LineNumberTable:
        line 1: 0

  static void report(int);
    Code:
         0: getstatic     #7                  // Field java/lang/System.out:Ljava/io/PrintStream;
         3: ldc           #13                 // String line 10: 5 errors
         5: invokevirtual #15                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
         8: iload_0
         9: iconst_5
        10: if_icmple     21
        13: getstatic     #7                  // Field java/lang/System.out:Ljava/io/PrintStream;
        16: ldc           #21                 // String too many
        18: invokevirtual #15                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
        21: return
      LineNumberTable:
        line 3: 0
        line 4: 8
        line 5: 13
        line 7: 21
}
