class Main {
  int count;

  Main();
    // descriptor: ()V
line 1:         0: aload_0
line 1:         1: invokespecial #1                  // Method java/lang/Object."<init>":()V
line 1:         4: return


  void capture(java.lang.String);
    // descriptor: (Ljava/lang/String;)V
line 5:         0: new           #7                  // class Main$1
line 5:         3: dup
line 5:         4: aload_0
line 5:         5: aload_1
line 5:         6: invokespecial #9                  // Method Main$1."<init>":(LMain;Ljava/lang/String;)V
line 5:         9: astore_2
line 11:        10: aload_2
line 11:        11: invokeinterface #12,  1           // InterfaceMethod java/lang/Runnable.run:()V
line 12:        16: return

}


class Main$1 implements java.lang.Runnable {
  final java.lang.String val$text;

  Main$1();
    // descriptor: (LMain;Ljava/lang/String;)V
line 5:         0: aload_0
line 5:         1: aload_2
line 5:         2: putfield      #1                  // Field val$text:Ljava/lang/String;
line 5:         5: aload_1
line 5:         6: dup
line 5:         7: invokestatic  #7                  // Method java/util/Objects.requireNonNull:(Ljava/lang/Object;)Ljava/lang/Object;
line 5:        10: pop
line 5:        11: pop
line 5:        12: aload_0
line 5:        13: invokespecial #13                 // Method java/lang/Object."<init>":()V
line 5:        16: return


  public void run();
    // descriptor: ()V
line 8:         0: getstatic     #19                 // Field java/lang/System.out:Ljava/io/PrintStream;
line 8:         3: aload_0
line 8:         4: getfield      #1                  // Field val$text:Ljava/lang/String;
line 8:         7: invokevirtual #25                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
line 9:        10: return

}


final class MyEnum extends java.lang.Enum<MyEnum> {
  private static final MyEnum[] $VALUES;

  public static MyEnum[] values();
    // descriptor: ()[LMyEnum;
line 15:         0: getstatic     #3                  // Field $VALUES:[LMyEnum;
line 15:         3: invokevirtual #7                  // Method "[LMyEnum;".clone:()Ljava/lang/Object;
line 15:         6: checkcast     #8                  // class "[LMyEnum;"
line 15:         9: areturn


  public static MyEnum valueOf(java.lang.String);
    // descriptor: (Ljava/lang/String;)LMyEnum;
line 15:         0: ldc           #1                  // class MyEnum
line 15:         2: aload_0
line 15:         3: invokestatic  #12                 // Method java/lang/Enum.valueOf:(Ljava/lang/Class;Ljava/lang/String;)Ljava/lang/Enum;
line 15:         6: checkcast     #1                  // class MyEnum
line 15:         9: areturn


  private MyEnum();
    // descriptor: (Ljava/lang/String;I)V
line 15:         0: aload_0
line 15:         1: aload_1
line 15:         2: iload_2
line 15:         3: invokespecial #18                 // Method java/lang/Enum."<init>":(Ljava/lang/String;I)V
line 15:         6: return


  private static MyEnum[] $values();
    // descriptor: ()[LMyEnum;
line 15:         0: iconst_0
line 15:         1: anewarray     #1                  // class MyEnum
line 15:         4: areturn


  static {};
    // descriptor: ()V
line 15:         0: invokestatic  #22                 // Method $values:()[LMyEnum;
line 15:         3: putstatic     #3                  // Field $VALUES:[LMyEnum;
line 15:         6: return

}