import java.lang.annotation.*;

@interface Help {
}

@Retention(RetentionPolicy.RUNTIME)
@interface Run {
    String value();
    int[] n();
}

@Help
@Run(value = "a", n = {1, 2})
class Hello<T> {
    @Deprecated
    void old() {
        System.out.println("old");
    }
}
