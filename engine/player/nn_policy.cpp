#include "player/nn_policy.hpp"
#include "util/util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace
{
constexpr int SUPPORTED_VERSION = 1;

bool is_space( char c )
{ return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::string trim( const std::string& s )
{
  std::size_t b = 0, e = s.size();
  while ( b < e && is_space( s[ b ] ) ) ++b;
  while ( e > b && is_space( s[ e - 1 ] ) ) --e;
  return s.substr( b, e - b );
}

class line_reader_t
{
  std::istream& in;
  std::string source;
  std::size_t line_no = 0;

public:
  line_reader_t( std::istream& in, std::string source ) : in( in ), source( std::move( source ) ) {}

  // Next non-empty, non-comment line (trimmed). Returns false at end of file.
  bool next( std::string& line )
  {
    std::string raw;
    while ( std::getline( in, raw ) )
    {
      ++line_no;
      line = trim( raw );
      if ( line.empty() || line[ 0 ] == '#' ) continue;
      return true;
    }
    if ( in.bad() ) fail( "read error" );
    return false;
  }

  std::string expect( const std::string& what )
  {
    std::string line;
    if ( !next( line ) ) fail( fmt::format( "unexpected end of file, expected {}", what ) );
    return line;
  }

  [[noreturn]] void fail( const std::string& msg ) const
  { throw std::runtime_error( fmt::format( "{}:{}: {}", source, line_no, msg ) ); }

  // Appends exactly `expected` numbers from `line` to `out`.
  void parse_numbers( const std::string& line, std::size_t expected, std::vector<double>& out ) const
  {
    const char* p = line.c_str();
    std::size_t count = 0;
    while ( true )
    {
      while ( is_space( *p ) ) ++p;
      if ( *p == '\0' ) break;
      char* end = nullptr;
      double v = std::strtod( p, &end );
      if ( end == p || ( *end != '\0' && !is_space( *end ) ) )
        fail( "invalid number" );
      if ( !std::isfinite( v ) ) fail( "non-finite number" );
      out.push_back( v );
      ++count;
      p = end;
    }
    if ( count != expected )
      fail( fmt::format( "expected {} numbers, got {}", expected, count ) );
  }

  // Parses "<keyword> <count>".
  std::size_t expect_section( const std::string& keyword )
  {
    auto tokens = util::string_split( expect( fmt::format( "'{}'", keyword ) ), " " );
    if ( tokens.size() != 2 || tokens[ 0 ] != keyword ) fail( fmt::format( "expected '{} <count>'", keyword ) );
    std::size_t n = util::to_unsigned( tokens[ 1 ] );
    if ( n == 0 ) fail( fmt::format( "'{}' count must be positive", keyword ) );
    return n;
  }
};

nn_activation_e parse_activation( const std::string& tok, const line_reader_t& r )
{
  if ( tok == "linear" ) return nn_activation_e::LINEAR;
  if ( tok == "relu" ) return nn_activation_e::RELU;
  if ( tok == "tanh" ) return nn_activation_e::TANH;
  r.fail( fmt::format( "unknown activation '{}' (expected linear, relu or tanh)", tok ) );
}
}  // namespace

nn_policy_data_t read_nn_policy( const std::string& path )
{
  std::ifstream file( path, std::ios::binary );
  if ( !file ) throw std::runtime_error( fmt::format( "cannot open policy file '{}'", path ) );

  std::ostringstream contents;
  contents << file.rdbuf();
  if ( file.bad() ) throw std::runtime_error( fmt::format( "cannot read policy file '{}'", path ) );

  nn_policy_data_t data;
  data.file_name   = path.substr( path.find_last_of( "/\\" ) + 1 );
  data.source_text = contents.str();

  std::istringstream in( data.source_text );
  line_reader_t r( in, path );

  // Version
  {
    auto tokens = util::string_split( r.expect( "'version'" ), " " );
    if ( tokens.size() != 2 || tokens[ 0 ] != "version" ) r.fail( "expected 'version <n>'" );
    data.version = util::to_int( tokens[ 1 ] );
    if ( data.version != SUPPORTED_VERSION )
      r.fail( fmt::format( "unsupported version {} (expected {})", tokens[ 1 ], SUPPORTED_VERSION ) );
  }

  // Inputs
  std::size_t n_inputs = r.expect_section( "inputs" );
  data.inputs.reserve( n_inputs );
  for ( std::size_t i = 0; i < n_inputs; ++i )
  {
    auto tokens = util::string_split( r.expect( "input line" ), " " );
    if ( tokens.size() != 3 ) r.fail( "expected '<expression> <offset> <scale>'" );
    nn_input_t input;
    input.expression = tokens[ 0 ];
    input.offset     = util::to_double( tokens[ 1 ] );
    input.scale      = util::to_double( tokens[ 2 ] );
    if ( input.scale == 0.0 ) r.fail( "scale must be nonzero" );
    data.inputs.push_back( std::move( input ) );
  }

  // Actions
  std::size_t n_actions = r.expect_section( "actions" );
  data.actions.reserve( n_actions );
  std::unordered_set<std::string> seen;
  for ( std::size_t i = 0; i < n_actions; ++i )
  {
    std::string line = r.expect( "action line" );
    if ( !seen.insert( line ).second ) r.fail( fmt::format( "duplicate action '{}'", line ) );
    data.actions.push_back( std::move( line ) );
  }

  // Layers, until end of file
  std::string line;
  std::size_t expected_in = n_inputs;
  while ( r.next( line ) )
  {
    auto tokens = util::string_split( line, " " );
    if ( tokens.size() != 4 || tokens[ 0 ] != "layer" ) r.fail( "expected 'layer <n_in> <n_out> <activation>'" );

    nn_layer_t layer;
    layer.n_in       = util::to_unsigned( tokens[ 1 ] );
    layer.n_out      = util::to_unsigned( tokens[ 2 ] );
    layer.activation = parse_activation( tokens[ 3 ], r );
    if ( layer.n_out == 0 ) r.fail( "layer output size must be positive" );
    if ( layer.n_in != expected_in )
      r.fail( fmt::format( "layer input size {} does not match previous size {}", tokens[ 1 ], expected_in ) );

    layer.weights.reserve( layer.n_in * layer.n_out );
    for ( std::size_t row = 0; row < layer.n_out; ++row )
      r.parse_numbers( r.expect( "weight row" ), layer.n_in, layer.weights );

    layer.bias.reserve( layer.n_out );
    r.parse_numbers( r.expect( "bias line" ), layer.n_out, layer.bias );

    layer.columns.resize( layer.weights.size() );
    for ( std::size_t o = 0; o < layer.n_out; ++o )
      for ( std::size_t k = 0; k < layer.n_in; ++k )
        layer.columns[ k * layer.n_out + o ] = layer.weights[ o * layer.n_in + k ];

    expected_in = layer.n_out;
    data.layers.push_back( std::move( layer ) );
  }

  if ( data.layers.empty() ) r.fail( "no layers defined" );
  if ( expected_in != n_actions )
    r.fail( fmt::format( "last layer output size {} does not match action count {}", expected_in, n_actions ) );

  return data;
}

std::string sha256_hex( const std::string& data )
{
  static constexpr std::array<uint32_t, 64> K = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
  std::array<uint32_t, 8> h = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };

  auto rotr = []( uint32_t x, int n ) { return ( x >> n ) | ( x << ( 32 - n ) ); };

  std::string msg = data;
  msg += '\x80';
  while ( msg.size() % 64 != 56 )
    msg += '\0';
  const uint64_t bits = static_cast<uint64_t>( data.size() ) * 8;
  for ( int shift = 56; shift >= 0; shift -= 8 )
    msg += static_cast<char>( ( bits >> shift ) & 0xff );

  for ( std::size_t block = 0; block < msg.size(); block += 64 )
  {
    std::array<uint32_t, 64> w{};
    for ( std::size_t i = 0; i < 64; ++i )
      w[ i / 4 ] = ( w[ i / 4 ] << 8 ) | static_cast<unsigned char>( msg[ block + i ] );
    for ( std::size_t i = 16; i < 64; ++i )
    {
      uint32_t s0 = rotr( w[ i - 15 ], 7 ) ^ rotr( w[ i - 15 ], 18 ) ^ ( w[ i - 15 ] >> 3 );
      uint32_t s1 = rotr( w[ i - 2 ], 17 ) ^ rotr( w[ i - 2 ], 19 ) ^ ( w[ i - 2 ] >> 10 );
      w[ i ] = w[ i - 16 ] + s0 + w[ i - 7 ] + s1;
    }

    auto v = h;
    for ( std::size_t i = 0; i < 64; ++i )
    {
      uint32_t s1 = rotr( v[ 4 ], 6 ) ^ rotr( v[ 4 ], 11 ) ^ rotr( v[ 4 ], 25 );
      uint32_t ch = ( v[ 4 ] & v[ 5 ] ) ^ ( ~v[ 4 ] & v[ 6 ] );
      uint32_t t1 = v[ 7 ] + s1 + ch + K[ i ] + w[ i ];
      uint32_t s0 = rotr( v[ 0 ], 2 ) ^ rotr( v[ 0 ], 13 ) ^ rotr( v[ 0 ], 22 );
      uint32_t t2 = s0 + ( ( v[ 0 ] & v[ 1 ] ) ^ ( v[ 0 ] & v[ 2 ] ) ^ ( v[ 1 ] & v[ 2 ] ) );
      v = { t1 + t2, v[ 0 ], v[ 1 ], v[ 2 ], v[ 3 ] + t1, v[ 4 ], v[ 5 ], v[ 6 ] };
    }
    for ( std::size_t i = 0; i < 8; ++i )
      h[ i ] += v[ i ];
  }

  std::string out;
  for ( uint32_t word : h )
    out += fmt::format( "{:08x}", word );
  return out;
}
