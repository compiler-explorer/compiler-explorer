Compiled from "example.java"
class Main$1 implements java.lang.Runnable {
  final java.lang.String val$text;
    descriptor: Ljava/lang/String;

  Main$1();
    descriptor: (LMain;Ljava/lang/String;)V
    Code:
         0: aload_0
         1: aload_2
         2: putfield      #1                  // Field val$text:Ljava/lang/String;
         5: aload_1
         6: dup
         7: invokestatic  #7                  // Method java/util/Objects.requireNonNull:(Ljava/lang/Object;)Ljava/lang/Object;
        10: pop
        11: pop
        12: aload_0
        13: invokespecial #13                 // Method java/lang/Object."<init>":()V
        16: return
      LineNumberTable:
        line 5: 0

  public void run();
    descriptor: ()V
    Code:
         0: getstatic     #19                 // Field java/lang/System.out:Ljava/io/PrintStream;
         3: aload_0
         4: getfield      #1                  // Field val$text:Ljava/lang/String;
         7: invokevirtual #25                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
        10: return
      LineNumberTable:
        line 8: 0
        line 9: 10
}
