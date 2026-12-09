// TritFabric server — Winsock HTTP/1.1 server. See http.hpp.
#include "http.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace tritfabric::srv {

namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;

std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

std::string_view strip(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

bool raw_send(SOCKET s, const char* p, size_t n) {
    while (n > 0) {
        const int k = ::send(s, p, static_cast<int>(std::min<size_t>(n, size_t{1} << 20)), 0);
        if (k <= 0) return false;
        p += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

struct WsaInit {
    WsaInit() {
        WSADATA d;
        if (WSAStartup(MAKEWORD(2, 2), &d) != 0) throw std::runtime_error("WSAStartup failed");
    }
    ~WsaInit() { WSACleanup(); }
};

void ensure_wsa() { static WsaInit init; }

}  // namespace

const char* http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

// ---------------------------------------------------------------------------------------------
// HttpResponse
// ---------------------------------------------------------------------------------------------

bool HttpResponse::send_all(const char* p, size_t n) {
    if (failed_) return false;
    if (!raw_send(static_cast<SOCKET>(sock_), p, n)) failed_ = true;
    return !failed_;
}

void HttpResponse::add_header(std::string_view name, std::string_view value) {
    extra_headers_.append(name).append(": ").append(value).append("\r\n");
}

void HttpResponse::send(int status, std::string_view content_type, std::string_view body) {
    if (started_) return;
    started_ = true;
    ended_ = true;
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) + "\r\n";
    if (!content_type.empty()) h.append("Content-Type: ").append(content_type).append("\r\n");
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += "Access-Control-Allow-Origin: *\r\n";
    h += extra_headers_;
    h += "\r\n";
    h.append(body);
    send_all(h.data(), h.size());
}

bool HttpResponse::begin_stream(std::string_view content_type) {
    if (started_) return !failed_;
    started_ = true;
    streaming_ = true;
    std::string h = "HTTP/1.1 200 OK\r\n";
    h.append("Content-Type: ").append(content_type).append("\r\n");
    h += "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nAccess-Control-Allow-Origin: *\r\nX-Accel-Buffering: no\r\n";
    h += extra_headers_;
    h += "\r\n";
    return send_all(h.data(), h.size());
}

bool HttpResponse::write(std::string_view data) {
    if (!streaming_ || ended_ || data.empty()) return !failed_;
    char len[24];
    const int k = std::snprintf(len, sizeof(len), "%zx\r\n", data.size());
    std::string frame;
    frame.reserve(data.size() + static_cast<size_t>(k) + 2);
    frame.append(len, static_cast<size_t>(k)).append(data).append("\r\n");
    return send_all(frame.data(), frame.size());
}

void HttpResponse::end_stream() {
    if (!streaming_ || ended_) return;
    ended_ = true;
    send_all("0\r\n\r\n", 5);
}

bool HttpResponse::client_gone() {
    if (failed_) return true;
    const SOCKET s = static_cast<SOCKET>(sock_);
    fd_set rd;
    FD_ZERO(&rd);
    FD_SET(s, &rd);
    timeval tv{0, 0};
    const int r = ::select(0, &rd, nullptr, nullptr, &tv);
    if (r < 0) return failed_ = true;
    if (r == 0) return false;
    char c;
    const int k = ::recv(s, &c, 1, MSG_PEEK);
    if (k > 0) return false;  // a pipelined request is waiting
    return failed_ = true;    // orderly close (0) or reset (< 0)
}

// ---------------------------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------------------------

HttpServer::HttpServer(const HttpOptions& o, Handler h) : o_(o), handler_(std::move(h)) { ensure_wsa(); }

HttpServer::~HttpServer() { stop(); }

void HttpServer::start() {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port = std::to_string(o_.port);
    if (getaddrinfo(o_.host.c_str(), port.c_str(), &hints, &res) != 0 || !res)
        throw std::runtime_error("cannot resolve listen address " + o_.host);
    const SOCKET s = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s == INVALID_SOCKET) {
        freeaddrinfo(res);
        throw std::runtime_error("socket() failed: " + std::to_string(WSAGetLastError()));
    }
    BOOL excl = TRUE;  // refuse to share the port with another listener
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof(excl));
    if (::bind(s, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0 || ::listen(s, SOMAXCONN) != 0) {
        const int err = WSAGetLastError();
        freeaddrinfo(res);
        closesocket(s);
        throw std::runtime_error("cannot listen on " + o_.host + ":" + port + " (WSA error " + std::to_string(err) +
                                 (err == WSAEADDRINUSE || err == WSAEACCES ? ": the port is in use" : "") + ")");
    }
    freeaddrinfo(res);
    listener_ = static_cast<uintptr_t>(s);
    accept_thr_ = std::thread([this] { accept_loop(); });
}

void HttpServer::stop() {
    if (stopping_.exchange(true)) return;
    if (listener_ != ~uintptr_t{0}) closesocket(static_cast<SOCKET>(listener_));
    if (accept_thr_.joinable()) accept_thr_.join();
    {
        std::lock_guard<std::mutex> lk(conn_mu_);
        for (const auto& c : conns_) ::shutdown(static_cast<SOCKET>(c.first), SD_BOTH);
    }
    for (int i = 0; i < 500 && n_conn_.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void HttpServer::accept_loop() {
    const SOCKET ls = static_cast<SOCKET>(listener_);
    while (!stopping_.load()) {
        sockaddr_storage addr{};
        int alen = sizeof(addr);
        const SOCKET c = ::accept(ls, reinterpret_cast<sockaddr*>(&addr), &alen);
        if (c == INVALID_SOCKET) {
            if (stopping_.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        BOOL nodelay = TRUE;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        DWORD to = static_cast<DWORD>(o_.send_timeout_ms);
        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&to), sizeof(to));
        char host[64] = "?";
        getnameinfo(reinterpret_cast<sockaddr*>(&addr), alen, host, sizeof(host), nullptr, 0, NI_NUMERICHOST);
        bool loopback = false;
        if (addr.ss_family == AF_INET) {
            loopback = (ntohl(reinterpret_cast<sockaddr_in*>(&addr)->sin_addr.s_addr) >> 24) == 127;
        } else if (addr.ss_family == AF_INET6) {
            const in6_addr& a = reinterpret_cast<sockaddr_in6*>(&addr)->sin6_addr;
            loopback = IN6_IS_ADDR_LOOPBACK(&a) || (IN6_IS_ADDR_V4MAPPED(&a) && a.s6_addr[12] == 127);
        }
        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            conns_[static_cast<uintptr_t>(c)] = 1;
        }
        n_conn_.fetch_add(1);
        std::thread([this, c, remote = std::string(host), loopback] { serve(static_cast<uintptr_t>(c), remote, loopback); }).detach();
    }
}

void HttpServer::serve(uintptr_t sock, std::string remote, bool loopback) {
    const SOCKET s = static_cast<SOCKET>(sock);
    std::string buf;
    char tmp[16384];
    const auto fill = [&]() -> bool {
        const int k = ::recv(s, tmp, sizeof(tmp), 0);
        if (k <= 0) return false;
        buf.append(tmp, static_cast<size_t>(k));
        return true;
    };
    for (bool keep = true; keep && !stopping_.load();) {
        size_t hend;
        while ((hend = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > kMaxHeaderBytes || !fill()) {
                keep = false;
                break;
            }
        }
        if (!keep) break;

        HttpRequest req;
        req.remote = remote;
        req.loopback = loopback;
        HttpResponse res(sock);
        const std::string_view head(buf.data(), hend);
        size_t line_end = head.find("\r\n");
        const std::string_view first = head.substr(0, line_end);
        const size_t sp1 = first.find(' ');
        const size_t sp2 = sp1 == std::string_view::npos ? sp1 : first.find(' ', sp1 + 1);
        if (sp2 == std::string_view::npos) {
            res.send(400, "text/plain", "malformed request line\n");
            break;
        }
        req.method = std::string(first.substr(0, sp1));
        for (char& c : req.method)
            if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
        std::string target(first.substr(sp1 + 1, sp2 - sp1 - 1));
        const bool http10 = first.substr(sp2 + 1) == "HTTP/1.0";
        if (const size_t q = target.find('?'); q != std::string::npos) {
            req.query = target.substr(q + 1);
            target.resize(q);
        }
        req.path = std::move(target);
        while (line_end != std::string_view::npos && line_end < head.size()) {
            const size_t b = line_end + 2;
            line_end = head.find("\r\n", b);
            const std::string_view line = head.substr(b, line_end == std::string_view::npos ? std::string_view::npos : line_end - b);
            const size_t colon = line.find(':');
            if (colon == std::string_view::npos) continue;
            req.headers[lower(std::string(strip(line.substr(0, colon))))] = std::string(strip(line.substr(colon + 1)));
        }
        buf.erase(0, hend + 4);

        size_t content_length = 0;
        if (const std::string* te = req.header("transfer-encoding"); te && lower(*te) != "identity") {
            res.send(411, "text/plain", "chunked request bodies are not supported; send Content-Length\n");
            break;
        }
        if (const std::string* cl = req.header("content-length")) {
            char* e = nullptr;
            const unsigned long long v = std::strtoull(cl->c_str(), &e, 10);
            if (e == cl->c_str() || *e) {
                res.send(400, "text/plain", "bad Content-Length\n");
                break;
            }
            if (v > o_.max_body) {
                res.send(413, "text/plain", "request body too large\n");
                break;
            }
            content_length = static_cast<size_t>(v);
        }
        if (const std::string* ex = req.header("expect"); ex && lower(*ex) == "100-continue" && buf.size() < content_length)
            raw_send(s, "HTTP/1.1 100 Continue\r\n\r\n", 25);
        bool body_ok = true;
        while (buf.size() < content_length)
            if (!fill()) {
                body_ok = false;
                break;
            }
        if (!body_ok) break;
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);

        const std::string* conn = req.header("connection");
        const std::string conn_l = conn ? lower(*conn) : std::string();
        keep = http10 ? conn_l == "keep-alive" : conn_l != "close";

        try {
            handler_(req, res);
        } catch (const std::exception& e) {
            if (!res.started()) res.send(500, "text/plain", std::string("internal error: ") + e.what() + "\n");
        } catch (...) {
            if (!res.started()) res.send(500, "text/plain", "internal error\n");
        }
        if (!res.started()) res.send(404, "text/plain", "not found\n");
        if (res.streaming()) res.end_stream();
        if (res.failed()) keep = false;
    }
    {
        std::lock_guard<std::mutex> lk(conn_mu_);
        conns_.erase(sock);
    }
    ::shutdown(s, SD_SEND);
    closesocket(s);
    n_conn_.fetch_sub(1);
}

}  // namespace tritfabric::srv
