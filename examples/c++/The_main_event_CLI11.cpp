// Use The main() Event GCC or Clang with:
// -std=c++26 -fthe-main-event -Wall -pedantic -Werror
// Select CLI11 2.7.2 in Libraries.

#include <CLI/CLI.hpp>
#include <algorithm>
#include <map>
#include <print>
#include <ranges>
#include <string>

using namespace std;

const map<string, string> meows {
 { "English", "meow" },
 { "French", "miaou" },
 { "German", "miau" }
};

struct arguments
{
 string language = "English";
 int count = 1;
 CLI::App parser { "Cats around the world" };

 arguments()
 {
  parser.add_option("-l,--language", language, "Cat language")
   ->check(CLI::IsMember({ "English", "French", "German" }));
  parser.add_option("-n,--count", count, "Number of meows")
   ->check(CLI::Range(1, 5));
 }

 void operator()(int argc, char **argv)
 {
  parser.parse(argc, argv);
 }
} args;

int main(args)
try
{
 println("{} cat:", args.language);
 ranges::for_each(views::iota(0, args.count),
  [](int) { println("{}", meows.at(args.language)); });
}
catch(const CLI::ParseError& error)
{
 return args.parser.exit(error);
}
