# LFM Studio (first version)

An Android app that runs [LFM2.5-8B-A1B](https://huggingface.co/xThr45hx/LFM2.5-8B-A1B-Tensor_G6) on the NPU of a Pixel 11 with 16 GB: no root, no Termux.
It downloads the model, starts [`lfm_serve`](../../models/lfm2_onecall/README.md) and shows its chat page.

**Status: runs on a Pixel 11 Pro XL** (Android 17, 2026-12-28): the 7.7 GB download took about 4 minutes, the model loaded with 32,768 tokens of context, and
chats over several turns worked, all as a normal app user through Google's Tachyon service. It works with SELinux enforcing too, no denials logged:
29.9 tok/s in a 64-token answer, 16 s for a repeated load. Not tested yet: a phone that was never rooted, speed and heat over a long chat.

## Install
Builds are made by GitHub (workflow "LFM Studio app"). In Termux, with `gh` signed in:
```sh
cd ~ && rm -f lfm-studio.apk && gh run download -R xThr45hx-npu/pixel-tensor-npu -n lfm-studio-apk && termux-open lfm-studio.apk
```
Android asks once whether Termux may install apps. Then open LFM Studio, tap **Download the model** (7.7 GB, use Wi-Fi) and **Start the model** (about a minute).
Stop a model server that runs in Termux first: two do not fit in memory. If something fails, **Show report** has a Copy button.

## How it works
| file | what |
|---|---|
| `build_native.sh` | compiles the unchanged C server with the Android NDK into `liblfm_serve.so`, a program with a library's name: Android unpacks only `lib*.so` to a folder apps may start programs from |
| `ModelFiles.java` | the download: one fixed version of the model repository, resumes, every file checked against Hugging Face's checksum |
| `ModelService.java` | keeps the download or the server alive with a notification, free storage check, server log |
| `MainActivity.java` | the screen: chip, memory and Wi-Fi warnings, then the chat page |

- The server listens on 127.0.0.1:8112 and asks for a random access token that only the app knows.
- It always uses Google's Tachyon service (`G6_TRANSPORT=tachyon`). Context: 32,768 tokens, the largest tried without root.
- After 30 minutes without the chat open the server stops and frees its memory. **Stop** in the notification does it at once.
- Uninstalling the app deletes the model. Updating does not, as long as both builds are signed with `test-only.p12`.
- That key is public, so **only install builds you got from this repository**, and use a private key before giving the app to others.
- The app targets SDK 36. From 37 on, Google's service wants the NPU declared; the manifest already has `uses-feature android.hardware.npu`, not tested.
- The shell is Java, because Android starts apps that way. The model runs in the C server; no Python anywhere.
