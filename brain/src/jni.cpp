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

#include "practice.hpp"
#include "../lab/cs_v2/policy.hpp"
extern "C" JNIEXPORT jstring JNICALL
Java_mingju_Brain_practice(JNIEnv* env,jobject,jstring request,jstring path,jint millis){
    if(!request||!path||env->GetStringUTFLength(request)>16384)return env->NewStringUTF("ERROR");
    const char* text=env->GetStringUTFChars(request,nullptr);
    if(!text)return nullptr;
    const char* file=env->GetStringUTFChars(path,nullptr);
    if(!file){env->ReleaseStringUTFChars(request,text);return nullptr;}
    std::string answer;
    try{answer=mingju::practice(text,file,millis,mingju::regional::gold::play);}
    catch(...){answer="ERROR";}
    env->ReleaseStringUTFChars(request,text);
    env->ReleaseStringUTFChars(path,file);
    return env->NewStringUTF(answer.c_str());
}
