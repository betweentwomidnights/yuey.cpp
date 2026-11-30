#include "server/training.h"
#include "training/process.h"
#include <cassert>
#include <chrono>
#include <iostream>

int main() {
    using namespace yue2::server;
    namespace fs=std::filesystem;
#ifdef _WIN32
    const auto pid=GetCurrentProcessId();
#else
    const auto pid=getpid();
#endif
    const auto root=fs::temp_directory_path()/("yuey-owner-test-"+std::to_string(pid));
    assert(!fs::exists(root)); fs::create_directories(root/"runs/live");
    const auto runtime=root/"runtime.json";
    training::write(runtime,"{\"run_root\":"+json::quote((root/"runs").string())+"}");
    training::write(root/"runs/live/request.json","{\"id\":\"live\",\"dataset\":\"fixture\"}");
    const auto identity=training::process_identity(pid); assert(!identity.empty());
    // The native workflow proves its ownership with the identity the server records.
    assert(yue2::training::own_process_identity()==identity);
    const auto owner=root/"runs/live/owner.json";
    training::write(owner,"{\"pid\":"+std::to_string(pid)+",\"identity\":"+json::quote(identity)+"}");
    training::Manager first(runtime); assert(first.active());
    // A fresh manager adopts a live worker without launching another process.
    training::Manager adopted(runtime); assert(adopted.active());
    bool reserved=false;
    auto reserve=[&]() { reserved=true; return true; };
    HttpRequest request; request.method="POST"; request.path="/training/api/runs/live/resume"; request.body="{}";
    assert(adopted.handle(request,reserve).status==409); assert(!reserved);
    request.path="/training/api/runs/live/stop";
    assert(adopted.handle(request,reserve).status==200);
    assert(fs::exists(root/"runs/live/stop.request"));
    assert(fs::exists(root/"runs/live/data/dora/stop.request"));
    assert(adopted.active()); // A stop request never releases ownership.
    training::write(owner,"{\"pid\":"+std::to_string(pid)+",\"identity\":\"wrong-creation-time\"}");
    assert(!adopted.active()); // PID reuse cannot resurrect an unrelated worker.
    for(const auto &id:{"../outside","a/b","a\\b",".","..","","CON","com1","LPT9"}) assert(!training::identifier(id));
    fs::create_directories(root/"models"); training::write(root/"models/common.gguf","fixture");
    auto metadata=json::parse("{\"companion\":{\"name\":\"common.gguf\",\"path\":\"missing-install/common.gguf\",\"strength\":1}}");
    assert(training::catalog_companion(metadata,root/"models",root/"runs")==root/"models/common.gguf");
    bool rejected=false;
    try { training::catalog_companion(json::parse("{\"companion\":{\"strength\":0.5}}"),root/"models",root/"runs"); }
    catch(const std::invalid_argument &) { rejected=true; }
    assert(rejected);
    // Only a trained style that names a companion is restricted to it; one
    // trained with "companion":"none" records null and renders like any adapter.
    assert(training::requires_companion(json::parse(R"({"format":"yue2-trained-style-v1","companion":{"name":"common.gguf"}})")));
    assert(training::requires_companion(json::parse(R"({"format":"yue2-trained-style-v1"})")));
    assert(!training::requires_companion(json::parse(R"({"format":"yue2-trained-style-v1","companion":null,"instrumental":true})")));
    assert(!training::requires_companion(json::parse(R"({"format":"other","companion":{"name":"common.gguf"}})")));
    // A bare-base DoRA style cannot take the companion beneath it; a LoRA one may.
    const auto bare_dora=json::parse(R"({"format":"yue2-trained-style-v1","companion":null,"settings":{"family":"dora","companion":"none"}})");
    const auto bare_lora=json::parse(R"({"format":"yue2-trained-style-v1","companion":null,"settings":{"family":"lora","companion":"none"}})");
    assert(training::trained_without_companion(bare_dora) && training::refuses_companion_stack(bare_dora));
    assert(training::trained_without_companion(bare_lora) && !training::refuses_companion_stack(bare_lora));
    const auto stacked=json::parse(R"({"format":"yue2-trained-style-v1","companion":{"name":"common.gguf"},"settings":{"family":"dora"}})");
    assert(!training::trained_without_companion(stacked) && !training::refuses_companion_stack(stacked));
    assert(!training::trained_without_companion(json::parse(R"({"format":"other","companion":null})")));
#ifndef _WIN32
    {
        // A worker inherits none of the server's descriptors. Launched while
        // the registry lock is held (as every admission does), it must not keep
        // the lock, or every later stop and resume is refused while it runs; nor
        // an ordinary descriptor such as the listening socket.
        const auto worker=root/"worker.sh";
        training::write(worker,"#!/bin/sh\nsleep 3\n");
        fs::permissions(worker,fs::perms::owner_all);
        int ends[2]; assert(pipe(ends)==0); // inheritable, like accept()'s sockets
        pid_t child=0;
        {
            training::RegistryLock held(root/"runs");
            child=static_cast<pid_t>(training::launch(worker,root/"runs/live","train",root));
        }
        // The child closes them after fork; give it a moment, then the lock
        // must be free although the worker sleeps on.
        bool free_again=false;
        for(int tries=0; tries<40 && !free_again; ++tries) {
            try { training::RegistryLock again(root/"runs"); free_again=true; }
            catch(const std::runtime_error &) { usleep(50000); }
        }
        assert(free_again); // the worker kept the registry lock
        close(ends[1]);
        const auto start=std::chrono::steady_clock::now();
        char byte=0; assert(read(ends[0],&byte,1)==0); // EOF now, not when the worker exits
        assert(std::chrono::steady_clock::now()-start<std::chrono::seconds(2));
        close(ends[0]);
        int status=0; assert(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==0);
    }
#endif
    assert(fs::canonical(root).parent_path()==fs::canonical(fs::temp_directory_path()));
    fs::remove_all(root);
    std::cout<<"Training owner adoption, stop and PID-reuse guards passed\n";
}
