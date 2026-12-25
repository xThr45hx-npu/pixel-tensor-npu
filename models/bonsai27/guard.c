// guard — runs ONE heavy program and never leaves it behind.   guard -t SECONDS [-w PID] [-p PORT] [-f PIDFILE] -- program args...
// The program is stopped (TERM, after 20 s KILL) when: guard gets TERM / INT / HUP, the time is over, guard's own parent dies, or process PID (the heavy-gate) is gone. If guard itself is killed hard, the kernel sends the program a TERM
// (PR_SET_PDEATHSIG). guard returns only after the program is gone and its memory is freed (reaped). -p: refuse to start when somebody already listens there, and check afterwards that the port is free. -f: "guardpid programpid".
// Why: Android's toybox `timeout` dies on TERM without passing it on; a 6 GB server stayed behind on 2026-12-24.
#include <arpa/inet.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static volatile sig_atomic_t g_sig; static void on(int s) { g_sig = s; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static int busy(int port) { const int s = socket(AF_INET, SOCK_STREAM, 0); struct sockaddr_in a = { 0 }; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); const int r = !connect(s, (struct sockaddr *)&a, sizeof a); close(s); return r; }
int main(int argc, char **argv) {
  double lim = 0; int port = 0, k; pid_t watch = 0; const char *pf = NULL; while ((k = getopt(argc, argv, "+t:w:p:f:")) > 0) { if (k == 't') lim = atof(optarg); else if (k == 'w') watch = atoi(optarg); else if (k == 'p') port = atoi(optarg); else if (k == 'f') pf = optarg; else return 2; }
  if (lim <= 0 || optind >= argc) { fprintf(stderr, "usage: guard -t SECONDS [-w PID] [-p PORT] [-f PIDFILE] -- program args...\n"); return 2; }
  if (port && busy(port)) { fprintf(stderr, "[guard] port %d is in use, not starting\n", port); return 4; }
  const pid_t up = getppid(); struct sigaction sa = { 0 }; sa.sa_handler = on; for (int s, i = 0; i < 3; ++i) { s = (int[]){ SIGTERM, SIGINT, SIGHUP }[i]; sigaction(s, &sa, NULL); } prctl(PR_SET_PDEATHSIG, SIGTERM); if (getppid() != up) return 5;
  const pid_t me = getpid(), p = fork(); if (p < 0) { perror("fork"); return 6; }
  if (!p) { prctl(PR_SET_PDEATHSIG, SIGTERM); if (getppid() != me) _exit(5); for (int i = 0; i < 3; ++i) signal((int[]){ SIGTERM, SIGINT, SIGHUP }[i], SIG_DFL); execvp(argv[optind], argv + optind); perror(argv[optind]); _exit(127); }
  if (pf) { FILE *f = fopen(pf, "w"); if (f) { fprintf(f, "%d %d\n", (int)me, (int)p); fclose(f); } }
  const double t0 = now(); double ts = 0; int st = 0, hard = 0; const char *why = NULL;
  for (;;) {
    const pid_t w = waitpid(p, &st, WNOHANG); if (w == p || (w < 0 && errno == ECHILD)) break;
    if (!why) { why = g_sig ? "asked to stop" : now() - t0 > lim ? "time is over" : getppid() != up ? "the job script is gone" : watch && kill(watch, 0) && errno == ESRCH ? "the gate is gone" : NULL; if (why) { ts = now(); kill(p, SIGTERM); } }
    else if (!hard && now() - ts > 20) { hard = 1; fprintf(stderr, "[guard] TERM was not enough, KILL\n"); kill(p, SIGKILL); }
    usleep(50000);
  }
  if (pf) unlink(pf);
  fprintf(stderr, "[guard] pid %d gone after %.1f s: %s%s\n", (int)p, now() - t0, why ? why : "ended by itself", port && busy(port) ? "; WARNING: the port still answers" : "");
  return why ? (strcmp(why, "asked to stop") ? 124 : 0) : WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
