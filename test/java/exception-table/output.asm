class Main {
  Main();
line 1:         0: aload_0
line 1:         1: invokespecial #1                  // Method java/lang/Object."<init>":()V
line 1:         4: return


  static int parse(java.lang.String);
line 4:         0: aload_0
line 4:         1: invokestatic  #7                  // Method java/lang/Integer.parseInt:(Ljava/lang/String;)I
line 4:         4: istore_1
line 8:         5: getstatic     #13                 // Field java/lang/System.out:Ljava/io/PrintStream;
line 8:         8: ldc           #19                 // String done
line 8:        10: invokevirtual #21                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
line 4:        13: iload_1
line 4:        14: ireturn
line 5:        15: astore_1
line 6:        16: iconst_m1
line 6:        17: istore_2
line 8:        18: getstatic     #13                 // Field java/lang/System.out:Ljava/io/PrintStream;
line 8:        21: ldc           #19                 // String done
line 8:        23: invokevirtual #21                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
line 6:        26: iload_2
line 6:        27: ireturn
line 8:        28: astore_3
line 8:        29: getstatic     #13                 // Field java/lang/System.out:Ljava/io/PrintStream;
line 8:        32: ldc           #19                 // String done
line 8:        34: invokevirtual #21                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
line 9:        37: aload_3
line 9:        38: athrow

      Exception table:
         from    to  target type
             0     5    15   Class java/lang/NumberFormatException
             0     5    28   any
            15    18    28   any

  static int square(int);
line 13:         0: iload_0
line 13:         1: iload_0
line 13:         2: imul
line 13:         3: ireturn

}
