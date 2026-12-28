Compiled from "example.java"
class Main {
  int count;
    descriptor: I

  Main();
    descriptor: ()V
    Code:
         0: aload_0
         1: invokespecial #1                  // Method java/lang/Object."<init>":()V
         4: return
      LineNumberTable:
        line 1: 0

  void capture(java.lang.String);
    descriptor: (Ljava/lang/String;)V
    Code:
         0: new           #7                  // class Main$1
         3: dup
         4: aload_0
         5: aload_1
         6: invokespecial #9                  // Method Main$1."<init>":(LMain;Ljava/lang/String;)V
         9: astore_2
        10: aload_2
        11: invokeinterface #12,  1           // InterfaceMethod java/lang/Runnable.run:()V
        16: return
      LineNumberTable:
        line 5: 0
        line 11: 10
        line 12: 16
}
