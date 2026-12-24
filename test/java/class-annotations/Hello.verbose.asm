Classfile /tmp/Hello.class
  Last modified 24 Dec 2026; size 637 bytes
  SHA-256 checksum 7474faa303fed6f3e907e0e36a60c6ba7cf4d46735995761d5b8e938a38e506c
  Compiled from "example.java"
class Hello<T extends java.lang.Object> extends java.lang.Object
  minor version: 0
  major version: 69
  flags: (0x0020) ACC_SUPER
  this_class: #21                         // Hello
  super_class: #2                         // java/lang/Object
  interfaces: 0, fields: 0, methods: 2, attributes: 4
Constant pool:
   #1 = Methodref          #2.#3          // java/lang/Object."<init>":()V
   #2 = Class              #4             // java/lang/Object
   #3 = NameAndType        #5:#6          // "<init>":()V
   #4 = Utf8               java/lang/Object
   #5 = Utf8               <init>
   #6 = Utf8               ()V
   #7 = Fieldref           #8.#9          // java/lang/System.out:Ljava/io/PrintStream;
   #8 = Class              #10            // java/lang/System
   #9 = NameAndType        #11:#12        // out:Ljava/io/PrintStream;
  #10 = Utf8               java/lang/System
  #11 = Utf8               out
  #12 = Utf8               Ljava/io/PrintStream;
  #13 = String             #14            // old
  #14 = Utf8               old
  #15 = Methodref          #16.#17        // java/io/PrintStream.println:(Ljava/lang/String;)V
  #16 = Class              #18            // java/io/PrintStream
  #17 = NameAndType        #19:#20        // println:(Ljava/lang/String;)V
  #18 = Utf8               java/io/PrintStream
  #19 = Utf8               println
  #20 = Utf8               (Ljava/lang/String;)V
  #21 = Class              #22            // Hello
  #22 = Utf8               Hello
  #23 = Utf8               Code
  #24 = Utf8               LineNumberTable
  #25 = Utf8               Deprecated
  #26 = Utf8               RuntimeVisibleAnnotations
  #27 = Utf8               Ljava/lang/Deprecated;
  #28 = Utf8               Signature
  #29 = Utf8               <T:Ljava/lang/Object;>Ljava/lang/Object;
  #30 = Utf8               SourceFile
  #31 = Utf8               example.java
  #32 = Utf8               LRun;
  #33 = Utf8               value
  #34 = Utf8               a
  #35 = Utf8               n
  #36 = Integer            1
  #37 = Integer            2
  #38 = Utf8               RuntimeInvisibleAnnotations
  #39 = Utf8               LHelp;
{
  Hello();
    descriptor: ()V
    flags: (0x0000)
    Code:
      stack=1, locals=1, args_size=1
         0: aload_0
         1: invokespecial #1                  // Method java/lang/Object."<init>":()V
         4: return
      LineNumberTable:
        line 14: 0

  void old();
    descriptor: ()V
    flags: (0x0000)
    Code:
      stack=2, locals=1, args_size=1
         0: getstatic     #7                  // Field java/lang/System.out:Ljava/io/PrintStream;
         3: ldc           #13                 // String old
         5: invokevirtual #15                 // Method java/io/PrintStream.println:(Ljava/lang/String;)V
         8: return
      LineNumberTable:
        line 17: 0
        line 18: 8
    Deprecated: true
    RuntimeVisibleAnnotations:
      0: #27()
        java.lang.Deprecated
}
Signature: #29                          // <T:Ljava/lang/Object;>Ljava/lang/Object;
SourceFile: "example.java"
RuntimeVisibleAnnotations:
  0: #32(#33=s#34,#35=[I#36,I#37])
    Run(
      value="a"
      n=[1,2]
    )
RuntimeInvisibleAnnotations:
  0: #39()
    Help
