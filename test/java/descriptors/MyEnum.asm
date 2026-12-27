Compiled from "example.java"
final class MyEnum extends java.lang.Enum<MyEnum> {
  private static final MyEnum[] $VALUES;
    descriptor: [LMyEnum;

  public static MyEnum[] values();
    descriptor: ()[LMyEnum;
    Code:
         0: getstatic     #3                  // Field $VALUES:[LMyEnum;
         3: invokevirtual #7                  // Method "[LMyEnum;".clone:()Ljava/lang/Object;
         6: checkcast     #8                  // class "[LMyEnum;"
         9: areturn
      LineNumberTable:
        line 15: 0

  public static MyEnum valueOf(java.lang.String);
    descriptor: (Ljava/lang/String;)LMyEnum;
    Code:
         0: ldc           #1                  // class MyEnum
         2: aload_0
         3: invokestatic  #12                 // Method java/lang/Enum.valueOf:(Ljava/lang/Class;Ljava/lang/String;)Ljava/lang/Enum;
         6: checkcast     #1                  // class MyEnum
         9: areturn
      LineNumberTable:
        line 15: 0

  private MyEnum();
    descriptor: (Ljava/lang/String;I)V
    Code:
         0: aload_0
         1: aload_1
         2: iload_2
         3: invokespecial #18                 // Method java/lang/Enum."<init>":(Ljava/lang/String;I)V
         6: return
      LineNumberTable:
        line 15: 0

  private static MyEnum[] $values();
    descriptor: ()[LMyEnum;
    Code:
         0: iconst_0
         1: anewarray     #1                  // class MyEnum
         4: areturn
      LineNumberTable:
        line 15: 0

  static {};
    descriptor: ()V
    Code:
         0: invokestatic  #22                 // Method $values:()[LMyEnum;
         3: putstatic     #3                  // Field $VALUES:[LMyEnum;
         6: return
      LineNumberTable:
        line 15: 0
}
