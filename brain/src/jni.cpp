#include "mingju.hpp"
#include <jni.h>

extern "C" JNIEXPORT jstring JNICALL
Java_mingju_Brain_analyze(JNIEnv* env, jobject, jstring text) {
    if (!text) return env->NewStringUTF("error header");
    if (env->GetStringUTFLength(text) > 16384) return env->NewStringUTF("error oversize");
    const char* chars = env->GetStringUTFChars(text, nullptr);
    if (!chars) return nullptr;
    try {
        auto result = mingju::analyze(chars);
        env->ReleaseStringUTFChars(text, chars);
        return env->NewStringUTF(result.c_str());
    } catch (...) {
        env->ReleaseStringUTFChars(text, chars);
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), "analysis failed");
        return nullptr;
    }
}
