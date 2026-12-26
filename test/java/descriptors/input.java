class Main {
    int count;

    void capture(String text) {
        Runnable r = new Runnable() {
            @Override
            public void run() {
                System.out.println(text);
            }
        };
        r.run();
    }
}

enum MyEnum {
}
