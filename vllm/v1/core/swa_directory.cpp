// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Single-threaded soft state. Keys and signed descriptors stay opaque.
// Each connection has one request outstanding, with a big-endian u16 length.
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

using Clock = std::chrono::steady_clock;
using std::string;
using namespace std::chrono_literals;

static string frame(const string& body) {
  auto n = htons(body.size());
  return string(reinterpret_cast<char*>(&n), 2) + body;
}

struct Directory {
  struct Peer {
    string hello;
    Clock::time_point until;
    size_t version;
  };
  struct Entry {
    size_t owner;
    string data;
    std::list<string>::iterator lru;
  };
  size_t capacity;
  size_t version = 1;
  std::unordered_map<size_t, Peer> peers;
  std::unordered_map<string, Entry> entries;
  std::list<string> lru;

  explicit Directory(size_t capacity) : capacity(capacity) {}

  void withdraw(size_t owner) {
    if (!peers.erase(owner)) return;
    ++version;
    for (auto it = entries.begin(); it != entries.end();) {
      if (it->second.owner == owner) {
        lru.erase(it->second.lru);
        it = entries.erase(it);
      } else {
        ++it;
      }
    }
  }

  void expire(Clock::time_point now) {
    for (auto it = peers.begin(); it != peers.end();) {
      auto cur = it++;
      if (cur->second.until <= now) withdraw(cur->first);
    }
  }

  string handle(size_t owner, const string& req, Clock::time_point now) {
    if (req.size() == 32) {
      auto it = entries.find(req);
      if (it == entries.end() || peers.at(it->second.owner).until <= now)
        return {};
      lru.splice(lru.end(), lru, it->second.lru);
      return it->second.data;
    }
    if (req == "-") {
      withdraw(owner);
      return "ok";
    }
    if (req.size() > 33 && req[0] == '+') {
      if (peers.size() >= capacity) return "?";
      peers[owner] = {req.substr(1), now + 15s, 0};
      ++version;
    }
    auto it = peers.find(owner);
    if (it == peers.end() || it->second.until <= now) return "?";
    if (req == "." || req[0] == '+') {
      auto& peer = it->second;
      peer.until = now + 15s;
      if (peer.version == version) return "ok";
      string reply = "+";
      for (const auto& [id, other] : peers) {
        if (id != owner && reply.size() + 2 + other.hello.size() <= 65535)
          reply += frame(other.hello);
      }
      peer.version = version;
      return reply;
    }
    if (req.size() <= 65 || req[0] != '=') return "?";
    string key = req.substr(1, 32);
    auto pos = entries.find(key);
    if (pos != entries.end()) {
      lru.erase(pos->second.lru);
    } else if (entries.size() == capacity) {
      entries.erase(lru.front());
      lru.pop_front();
    }
    entries[key] = {owner, req.substr(33), lru.insert(lru.end(), key)};
    return "ok";
  }
};

struct Session {
  size_t id;
  string input;
  string output;

  bool run(pollfd& fd, Directory& dir) {
    if (fd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
    if (fd.revents & POLLIN) {
      char buf[1026];
      auto n = recv(fd.fd, buf, sizeof(buf), 0);
      if (n < 0) return errno == EAGAIN || errno == EINTR;
      if (!n) return false;
      input.append(buf, n);
      if (input.size() < 2) return true;
      size_t len = (uint8_t(input[0]) << 8) | uint8_t(input[1]);
      if (len > 1024 || input.size() > len + 2) return false;
      if (input.size() < len + 2) return true;
      output = frame(dir.handle(id, input.substr(2), Clock::now()));
      input.clear();
    }
    fd.events = POLLOUT;
    auto n = send(fd.fd, output.data(), output.size(), MSG_NOSIGNAL);
    if (n < 0) return errno == EAGAIN || errno == EINTR;
    output.erase(0, n);
    if (output.empty()) fd.events = POLLIN;
    return true;
  }
};

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: swa-directory BIND_IPV4 PORT CAPACITY\n");
    return 2;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  auto parse = [](const char* arg) {
    const char* end = arg + strlen(arg);
    int value;
    auto [p, ec] = std::from_chars(arg, end, value);
    return ec == std::errc{} && p == end ? value : -1;
  };
  int port = parse(argv[2]), capacity = parse(argv[3]);
  if (port < 0 || port > 65535 || capacity <= 0 ||
      inet_pton(AF_INET, argv[1], &addr.sin_addr) != 1)
    return 2;
  addr.sin_port = htons(port);
  int server = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0), one = 1;
  setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  setsockopt(server, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  if (bind(server, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) ||
      listen(server, 256)) {
    perror("directory");
    return 1;
  }
  socklen_t size = sizeof(addr);
  getsockname(server, reinterpret_cast<sockaddr*>(&addr), &size);
  printf("%d\n", ntohs(addr.sin_port));
  fflush(stdout);
  Directory dir(capacity);
  size_t seq = 0;
  std::vector<pollfd> fds{{server, POLLIN, 0}};
  std::unordered_map<int, Session> clients;
  auto tick = Clock::now();
  for (;;) {
    if (poll(fds.data(), fds.size(), 250) < 0) {
      if (errno == EINTR) continue;
      return 1;
    }
    auto now = Clock::now();
    if (now >= tick) {
      dir.expire(now);
      tick = now + 250ms;
    }
    for (size_t i = fds.size() - 1; i > 0; --i) {
      auto& fd = fds[i];
      if (fd.revents && !clients.at(fd.fd).run(fd, dir)) {
        clients.erase(fd.fd);
        close(fd.fd);
        fd = fds.back();
        fds.pop_back();
      }
    }
    if (fds.front().revents & POLLIN) {
      int fd = accept4(server, nullptr, nullptr, SOCK_NONBLOCK);
      if (fd < 0) continue;
      if (clients.size() >= std::max<size_t>(64, 2ULL * capacity)) {
        close(fd);
        continue;
      }
      clients[fd].id = ++seq;
      fds.push_back({fd, POLLIN, 0});
    }
  }
}
