// Manual multi-process reduce smoke test: bootstraps a World from CLI
// args and runs one or more boltccl::reduce() calls, with root computing
// the expected result independently each iteration. Not a benchmark;
// see benchmarks/tcp_pingpong.cpp for transport-level performance
// testing.

#include <boltccl/collectives.hpp>
#include <boltccl/tcp_world.hpp>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

    struct Options
    {
        std::size_t rank = 0;
        std::vector<boltccl::PeerEndpoint> peers;
        std::string bind_address;
        int busy_poll_us = 0;
        std::size_t count = 16;
        boltccl::DataType datatype = boltccl::DataType::Float32;
        boltccl::ReduceOp op = boltccl::ReduceOp::Sum;
        std::size_t root = 0;
        int iterations = 1;
    };

    void print_usage(const char *program)
    {
        std::cerr
            << "Usage:\n"
            << "  " << program
            << " --rank R --peers HOST:PORT,HOST:PORT,... "
            << "[--bind ADDRESS] [--busy-poll MICROSECONDS] "
            << "[--count N] [--datatype int32|int64|float32|float64] "
            << "[--op sum|product|min|max] [--root R] "
            << "[--iterations N]\n\n"
            << "Example:\n"
            << "  " << program
            << " --rank 1 --peers "
            << "127.0.0.1:18515,127.0.0.1:18516,127.0.0.1:18517 "
            << "--count 1024 --datatype float32 --op sum --root 2 "
            << "--iterations 10\n";
    }

    boltccl::PeerEndpoint parse_peer(const std::string &text)
    {
        const std::size_t colon = text.rfind(':');

        if (colon == std::string::npos || colon == 0 ||
            colon == text.size() - 1)
        {
            throw std::runtime_error("invalid peer endpoint: " + text);
        }

        boltccl::PeerEndpoint peer;
        peer.host = text.substr(0, colon);

        const std::string port_text = text.substr(colon + 1);

        unsigned long port_value = 0;

        try
        {
            std::size_t consumed = 0;
            port_value = std::stoul(port_text, &consumed);

            if (consumed != port_text.size())
            {
                throw std::runtime_error("trailing characters");
            }
        }
        catch (const std::exception &)
        {
            throw std::runtime_error("invalid port in peer endpoint: " + text);
        }

        if (port_value == 0 || port_value > 65535)
        {
            throw std::runtime_error("invalid port in peer endpoint: " + text);
        }

        peer.port = static_cast<std::uint16_t>(port_value);

        return peer;
    }

    std::vector<boltccl::PeerEndpoint> parse_peers(const std::string &input)
    {
        std::vector<boltccl::PeerEndpoint> peers;

        std::size_t start = 0;

        while (start < input.size())
        {
            const std::size_t comma = input.find(',', start);
            const std::size_t end =
                comma == std::string::npos ? input.size() : comma;

            peers.push_back(parse_peer(input.substr(start, end - start)));

            if (comma == std::string::npos)
            {
                break;
            }

            start = comma + 1;
        }

        return peers;
    }

    unsigned long parse_unsigned(
        const std::string &name,
        const std::string &value_text)
    {
        unsigned long value = 0;

        try
        {
            std::size_t consumed = 0;
            value = std::stoul(value_text, &consumed);

            if (consumed != value_text.size())
            {
                throw std::runtime_error("trailing characters");
            }
        }
        catch (const std::exception &)
        {
            throw std::runtime_error("invalid " + name + " value: " + value_text);
        }

        return value;
    }

    boltccl::DataType parse_datatype(const std::string &text)
    {
        if (text == "int32") return boltccl::DataType::Int32;
        if (text == "int64") return boltccl::DataType::Int64;
        if (text == "float32") return boltccl::DataType::Float32;
        if (text == "float64") return boltccl::DataType::Float64;

        throw std::runtime_error("invalid --datatype value: " + text);
    }

    boltccl::ReduceOp parse_op(const std::string &text)
    {
        if (text == "sum") return boltccl::ReduceOp::Sum;
        if (text == "product") return boltccl::ReduceOp::Product;
        if (text == "min") return boltccl::ReduceOp::Min;
        if (text == "max") return boltccl::ReduceOp::Max;

        throw std::runtime_error("invalid --op value: " + text);
    }

    const char *datatype_name(boltccl::DataType datatype)
    {
        switch (datatype)
        {
        case boltccl::DataType::Int32: return "int32";
        case boltccl::DataType::Int64: return "int64";
        case boltccl::DataType::Float32: return "float32";
        case boltccl::DataType::Float64: return "float64";
        default: break;
        }

        return "unknown";
    }

    const char *op_name(boltccl::ReduceOp op)
    {
        switch (op)
        {
        case boltccl::ReduceOp::Sum: return "sum";
        case boltccl::ReduceOp::Product: return "product";
        case boltccl::ReduceOp::Min: return "min";
        case boltccl::ReduceOp::Max: return "max";
        }

        return "unknown";
    }

    Options parse_options(int argc, char **argv)
    {
        Options options;

        bool have_rank = false;
        bool have_peers = false;

        for (int i = 1; i < argc; ++i)
        {
            const std::string argument = argv[i];

            auto require_value = [&](const std::string &name)
            {
                if (i + 1 >= argc)
                {
                    throw std::runtime_error("missing value for " + name);
                }

                return std::string(argv[++i]);
            };

            if (argument == "--rank")
            {
                options.rank =
                    static_cast<std::size_t>(
                        parse_unsigned(argument, require_value(argument)));
                have_rank = true;
            }
            else if (argument == "--peers")
            {
                options.peers = parse_peers(require_value(argument));
                have_peers = true;
            }
            else if (argument == "--bind")
            {
                options.bind_address = require_value(argument);
            }
            else if (argument == "--count")
            {
                options.count =
                    static_cast<std::size_t>(
                        parse_unsigned(argument, require_value(argument)));
            }
            else if (argument == "--datatype")
            {
                options.datatype = parse_datatype(require_value(argument));
            }
            else if (argument == "--op")
            {
                options.op = parse_op(require_value(argument));
            }
            else if (argument == "--root")
            {
                options.root =
                    static_cast<std::size_t>(
                        parse_unsigned(argument, require_value(argument)));
            }
            else if (argument == "--busy-poll")
            {
                const std::string value_text = require_value(argument);

                long value = 0;
                std::size_t consumed = 0;

                try
                {
                    value = std::stol(value_text, &consumed);
                }
                catch (const std::exception &)
                {
                    throw std::runtime_error(
                        "invalid --busy-poll value: " + value_text);
                }

                if (consumed != value_text.size() || value < 0 ||
                    value > 1000000)
                {
                    throw std::runtime_error(
                        "invalid --busy-poll value: " + value_text +
                        " (must be an integer between 0 and 1000000)");
                }

                options.busy_poll_us = static_cast<int>(value);
            }
            else if (argument == "--iterations")
            {
                const std::string value_text = require_value(argument);

                long value = 0;
                std::size_t consumed = 0;

                try
                {
                    value = std::stol(value_text, &consumed);
                }
                catch (const std::exception &)
                {
                    throw std::runtime_error(
                        "invalid --iterations value: " + value_text);
                }

                if (consumed != value_text.size() || value <= 0)
                {
                    throw std::runtime_error(
                        "invalid --iterations value: " + value_text +
                        " (must be a positive integer)");
                }

                options.iterations = static_cast<int>(value);
            }
            else if (argument == "--help" || argument == "-h")
            {
                print_usage(argv[0]);
                std::exit(0);
            }
            else
            {
                throw std::runtime_error("unknown argument: " + argument);
            }
        }

        if (!have_rank)
        {
            throw std::runtime_error("--rank is required");
        }

        if (!have_peers)
        {
            throw std::runtime_error("--peers is required");
        }

        return options;
    }

    // Deterministic values kept small ([1, 7]) so Product cannot
    // explode numerically even at moderate --count / rank counts,
    // matching tests/reduce_test.cpp's approach.
    template <typename T>
    T generate_value(std::size_t rank, std::size_t element, int iteration)
    {
        const long value =
            (static_cast<long>(rank) + static_cast<long>(element) +
             iteration) %
                7 +
            1;

        return static_cast<T>(value);
    }

    template <typename T>
    void combine(T &acc, T value, boltccl::ReduceOp op)
    {
        switch (op)
        {
        case boltccl::ReduceOp::Sum:
            acc = acc + value;
            break;
        case boltccl::ReduceOp::Product:
            acc = acc * value;
            break;
        case boltccl::ReduceOp::Min:
            acc = acc < value ? acc : value;
            break;
        case boltccl::ReduceOp::Max:
            acc = acc > value ? acc : value;
            break;
        }
    }

    template <typename T>
    void run_iteration(
        boltccl::World &world,
        std::size_t world_size,
        const Options &options,
        int iteration)
    {
        const std::size_t rank = world.rank();

        std::vector<T> send(options.count);

        for (std::size_t i = 0; i < options.count; ++i)
        {
            send[i] = generate_value<T>(rank, i, iteration);
        }

        std::vector<T> recv(rank == options.root ? options.count : 0);

        boltccl::reduce(
            world, send.data(), rank == options.root ? recv.data() : nullptr,
            options.count, options.datatype, options.op, options.root);

        if (rank == options.root)
        {
            for (std::size_t i = 0; i < options.count; ++i)
            {
                T expected = generate_value<T>(0, i, iteration);

                for (std::size_t r = 1; r < world_size; ++r)
                {
                    combine(expected, generate_value<T>(r, i, iteration), options.op);
                }

                if (recv[i] != expected)
                {
                    throw std::runtime_error(
                        "iteration " + std::to_string(iteration) +
                        ": element " + std::to_string(i) +
                        " does not match independently computed expected "
                        "result");
                }
            }
        }
    }

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const Options options = parse_options(argc, argv);

        boltccl::TcpWorldOptions world_options;
        world_options.rank = options.rank;
        world_options.peers = options.peers;
        world_options.bind_address = options.bind_address;
        world_options.tcp.busy_poll_us = options.busy_poll_us;

        auto world = boltccl::create_tcp_world(world_options);

        std::cout
            << "rank=" << world->rank()
            << " world_size=" << world->size()
            << " count=" << options.count
            << " datatype=" << datatype_name(options.datatype)
            << " op=" << op_name(options.op)
            << " root=" << options.root << '\n';

        for (int iteration = 1; iteration <= options.iterations; ++iteration)
        {
            switch (options.datatype)
            {
            case boltccl::DataType::Int32:
                run_iteration<std::int32_t>(
                    *world, world->size(), options, iteration);
                break;
            case boltccl::DataType::Int64:
                run_iteration<std::int64_t>(
                    *world, world->size(), options, iteration);
                break;
            case boltccl::DataType::Float32:
                run_iteration<float>(*world, world->size(), options, iteration);
                break;
            case boltccl::DataType::Float64:
                run_iteration<double>(
                    *world, world->size(), options, iteration);
                break;
            default: throw std::runtime_error("this tool does not support that datatype");
            }

            std::cout
                << "rank " << world->rank() << " iteration " << iteration
                << "/" << options.iterations << ": OK\n";
        }

        std::cout << "rank " << world->rank() << ": PASS\n";

        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
