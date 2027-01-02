class Main {
  Main();
line 1:         0: aload_0
line 1:         1: invokespecial #1                  // Method java/lang/Object."<init>":()V
line 1:         4: return


  static void report(int);
line 3:         0: getstatic     #7                  // Field java/lang/System.out:Ljava/io/PrintStream;
line 3:         3: ldc           #13                 // String line 10: 5 errors
line 3:         5: invokevirtual #15                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
line 4:         8: iload_0
line 4:         9: iconst_5
line 4:        10: if_icmple     21
line 5:        13: getstatic     #7                  // Field java/lang/System.out:Ljava/io/PrintStream;
line 5:        16: ldc           #21                 // String too many
line 5:        18: invokevirtual #15                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
line 7:        21: return

}
